// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   qwen4_fp8_gdn_mk.o — 1-Launch 24-TPC RMW-Barrier Fused GDN Verify Megakernel!
//
// Fuses all 3 GDN stages (`gdn_dec_2h` + `gdn_s2` + `gdn_out_nq`) into ONE 24-TPC launch
// with < 32 KiB .text (100% L1 I-Cache resident!) and ZERO inner-loop VRF spills:
//   Phase 1 (24 TPCs, balanced complementary split):
//     - TPC  0..15: 3 half-heads each (heads 0..23) -> pu_buf (SRAM)
//     - TPC 16..23: 1 full head each (heads 24..31) -> VLM P/U (0 pu_buf traffic!)
//   Phase 2 (unified 2-iteration loop -> SINGLE copy in .text, split Recurrence + Norm/Gate for 0 VRF spills!):
//     - ph=0 (pre-Barrier 1): TPC 16..23 immediately run head 24+(tid-16) hidden behind TPC 0..15's 3rd half-head!
//     - Barrier 1 (24-TPC SRAM RMW counter on mk_sync row 120, ~1.2 us)
//     - ph=1 (post-Barrier 1): ALL 24 TPCs run EXACTLY 1 head (h = tid in 0..23) -> gdn_o_bf16 + pmax_v!
//   Barrier 2 (24-TPC SRAM RMW counter on mk_sync row 121, ~1.2 us; TPC 16..23 exit after RMW add)
//   Phase 3 (16 TPCs, tid = 0..15, < 0.7 us):
//     - 24-vec global max across mk_sync[128..151] -> exact dm_rcp(sc) -> out_sc + parallel 256-col/TPC out_f8!
//
// Compact 56 KiB VLM (<= 80 KiB Large-VLM, small_vlm = 0), 15 tensors (<= 16)!
// 100% bit-exact out_f8 & out_sc with `gdn_dec_2h` + `gdn_s2` + `gdn_out_nq`!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 gmk_s_lo[64];    // 16 KiB (Phase 1: 64 rows S; Phase 2: [0..7] reused for o.v1!)
__local__ float64 gmk_s_hi[64];    // 16 KiB (Phase 1: 64 rows S; Phase 2: [0..7] reused for o.v2!)
__local__ float64 gmk_q[16];       //  4 KiB (0..7 lo, 8..15 hi)
__local__ float64 gmk_k[16];       //  4 KiB (0..7 lo, 8..15 hi)
__local__ float64 gmk_d_lo[8];     //  2 KiB
__local__ float64 gmk_d_hi[8];     //  2 KiB
__local__ float64 gmk_ki[16];      //  4 KiB (0..7 lo, 8..15 hi)
__local__ float64 gmk_p_lo[8];     //  2 KiB
__local__ float64 gmk_p_hi[8];     //  2 KiB
__local__ float64 gmk_u_lo[8];     //  2 KiB
__local__ float64 gmk_u_hi[8];     //  2 KiB
// Total VLM = 56 KiB (<= 80 KiB Large-VLM, 24 KiB headroom!)

static inline bfloat128 gmk_rescale_bf128(bfloat128 raw, float64 w0, float64 w1, float64 xsc) {
    const float128 yv = v_convert_bf16_to_f32_all_b(raw);
    return v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(yv, w0 * xsc, w1 * xsc));
}

static inline float64 gmk_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

static inline float64 gmk_rsqrt2(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 gmk_rep_src_h16(float64 src, int h16) {
    const int d2 = (h16 >> 1) & 3;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float128 gmk_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

static inline float64 gmk_max64(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m4, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m2, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m1, 0, 0));
    return v;
}

static inline minifloat256 gmk_pack_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline float64 gmk_rep8_all(float64 v) {
    float64 d = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, v);
    const float64 d_sw = v_f32_mov_group_b(d, DM_ALL_MASK, DM_SWAP_GRP, d);
    return v_f32_mov_dual_group_all_b(
        d_sw, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, d);
}

#define GMK_RSQRT2(X0, X1, Y0, Y1) do {                                                             \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                         \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                            \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                       \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                       \
} while (0)

#define GMK_ROW_SUM1(V0, M4, M2, M1) do {                                                           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
} while (0)

#define GMK_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                       \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
} while (0)

#define GMK_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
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

#define GMK_WY_UPD_4_X2(SA, SB, SC, SD, D0, D1, D2, D3) do {                                        \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0); tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1); \
    tq0 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tq0); tq1 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tq1); \
    (SA) = v_f32_mac_x2_b(dj, tk0, tk0, (SA), 0); (SB) = v_f32_mac_x2_b(dj, tk1, tk1, (SB), 0);     \
    (SC) = v_f32_mac_x2_b(dj, tq0, tq0, (SC), 0); (SD) = v_f32_mac_x2_b(dj, tq1, tq1, (SD), 0);     \
} while (0)

#define GMK_PROJ_VLM_ROW(R_IDX, SH_IDX) do {                                                        \
    const float128 sv_ = {gmk_s_lo[(R_IDX)], gmk_s_hi[(R_IDX)]};                                    \
    const uchar256 shm_ = (uchar256)(SH_IDX);                                                       \
    tk0 = v_f32_shuffle_b(kr0, shm_, 0, tk0); tq0 = v_f32_shuffle_b(qr0, shm_, 0, tq0);             \
    tk1 = v_f32_shuffle_b(kr1, shm_, 0, tk1); tq1 = v_f32_shuffle_b(qr1, shm_, 0, tq1);             \
    p0 = v_f32_mac_x2_b(sv_, tk0, tk0, p0, 0); u0 = v_f32_mac_x2_b(sv_, tq0, tq0, u0, 0);           \
    p1 = v_f32_mac_x2_b(sv_, tk1, tk1, p1, 0); u1 = v_f32_mac_x2_b(sv_, tq1, tq1, u1, 0);           \
} while (0)

static inline void gmk_load_qk(tensor qkv_in, int h_kv, int K, float l2_eps,
                               uchar256 m4, uchar256 m2, uchar256 m1) {
    const float q_scale = 0.08838834764831845f;
    const int q_col = h_kv << 7;
    const int k_col = 2048 + q_col;
#pragma loop_unroll(1)
    for (int k = 0; k < K; ++k) {
        const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, k, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
        const float128 kf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, k, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
        float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
        float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
        GMK_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
        float64 rq, rk;
        GMK_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
        const float64 rqs = rq * q_scale;
        gmk_q[k] = qf.v1 * rqs; gmk_q[8 + k] = qf.v2 * rqs;
        gmk_k[k] = kf.v1 * rk;  gmk_k[8 + k] = kf.v2 * rk;
    }
}

void main(tensor qkv_in,       //  0: [8192, R_pad] BF16 (SRAM)
          tensor z_in,         //  1: [4096, R_pad] BF16 (SRAM)
          tensor g_in,         //  2: [32, R_pad] F32 (SRAM)
          tensor beta_in,      //  3: [32, R_pad] F32 (SRAM)
          tensor norm_w,       //  4: [128] F32 (HBM)
          tensor s_pool_io,    //  5: [128, 128, 32, max_slots] F32 (HBM, in/out)
          tensor pu_buf,       //  6: [128, 16, 2, 32] F32 (SRAM)
          tensor log_pool_io,  //  7: [128, 65, max_vk, 2, max_slots] F32 (HBM, in/out)
          tensor slot_meta,    //  8: [4, 1] I32 (HBM)
          tensor in_xsc,       //  9: [R_pad] F32 (SRAM)
          tensor in_z_ws,      // 10: [4096] F32 (HBM)
          tensor gdn_o_bf16,   // 11: [4096, R_pad] BF16 (SRAM)
          tensor out_f8,       // 12: [4096, R_pad] FP8_143 (SRAM)
          tensor out_sc,       // 13: [R_pad] F32 (SRAM)
          tensor mk_sync,      // 14: [64, 256] I32 (SRAM)
          float l2_eps, float norm_eps, int K_srf, int R_pad_srf, int flags)
{
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;
    cache_invalidate(SW_D | SW_RST_D_PREF);

    const int global_reset  = flags & 1;
    const int snap_mode     = (flags >> 1) & 3;
    const int use_silu_gate = (flags >> 3) & 1;
    const int K             = (K_srf > 0) ? K_srf : 1;
    const int R_pad         = (R_pad_srf >= K) ? R_pad_srf : K;

    int5 fl_c = {0, 96 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);

    const int slot      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, slot_meta));
    const int pending_a = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, slot_meta));
    const int log_cur   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, 0, 0, 0, 0}, slot_meta)) & 1;
    const int flags_b   = s_i32_ld_g((__global__ int*)gen_addr((int5){3, 0, 0, 0, 0}, slot_meta));
    const int reset_b   = global_reset | (flags_b & 1);
    const int log_nxt   = log_cur ^ 1;

    const float64 z0    = 0.0f;
    const float128 z128 = {0.0f, 0.0f};
    const float inv_128 = 1.0f / 128.0f;
    const uint64 lanes  = read_lane_id_4b_b();
    const int64 il_vec  = as_int64(lanes);
    const uint64 l8     = lanes & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4   = *((const uchar256*)&c4_u);
    const uchar256 m2   = *((const uchar256*)&c2_u);
    const uchar256 m1   = *((const uchar256*)&c1_u);

    float64 pmax_v = z0;
    float64 tk0 = z0, tk1 = z0, tq0 = z0, tq1 = z0;

    // =========================================================================
    // Phase 1: Complementary Split across 24 TPCs
    //   TPC  0..15: 3 half-heads each (heads 0..23) -> pu_buf
    //   TPC 16..23: 2 half-heads = 1 full head (heads 24..31) -> VLM P/U
    // =========================================================================
    const int is_hi     = (tid >> 4); // 0 for tid 0..15, 1 for tid 16..23
    int cached_hkv      = -1;
    {
        const int n_items   = 3 - is_hi;
        const int item_base = (is_hi != 0) ? (48 + ((tid - 16) << 1)) : (tid * 3);
        int cached_hlog     = -1;
        float64 D_tot       = 1.0f;

#pragma loop_unroll(1)
        for (int m = 0; m < n_items; ++m) {
            const int item = item_base + m;
            const int h    = item >> 1;
            const int dk_h = (item & 1) | ((flags >> 24) & 2);
            const int h_kv = h >> 1;
            if (h_kv != cached_hkv) {
                gmk_load_qk(qkv_in, h_kv, K, l2_eps, m4, m2, m1);
                cached_hkv = h_kv;
            }
            if (h != cached_hlog) {
                D_tot = 1.0f;
                if (pending_a > 0) {
                    float64 suf = 1.0f;
#pragma loop_unroll(1)
                    for (int j = pending_a - 1; j >= 0; --j) {
                        const float128 d_raw = {v_f32_ld_tnsr_b((int5){0,  h, j, log_cur, slot}, log_pool_io, SW_L0CS),
                                                v_f32_ld_tnsr_b((int5){64, h, j, log_cur, slot}, log_pool_io, SW_L0CS)};
                        const float128 d_sc = v_f32_mul_x2_b(d_raw, suf, suf);
                        gmk_d_lo[j] = d_sc.v1; gmk_d_hi[j] = d_sc.v2;
                        gmk_ki[j]     = v_f32_ld_tnsr_b((int5){0,  32 + h, j, log_cur, slot}, log_pool_io, SW_L0CS);
                        gmk_ki[8 + j] = v_f32_ld_tnsr_b((int5){64, 32 + h, j, log_cur, slot}, log_pool_io, SW_L0CS);
                        const float gj_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, log_cur, slot}, log_pool_io));
                        suf = suf * gmk_exp_f32((float64)gj_s);
                    }
                    D_tot = suf;
                }
                cached_hlog = h;
            }
            const int ch_h16_beg = dk_h << 3;
            const int h_off      = (dk_h != 0) ? 8 : 0;
            const int do_ld      = (reset_b == 0);
            const int commit_sa  = ((snap_mode != 0) & ((pending_a > 0) | (reset_b != 0)));

            // Pass 1: Stream 64 rows of s_pool_io 8 rows at a time
#pragma loop_unroll(1)
            for (int l8i = 0; l8i < 8; ++l8i) {
                const int h16 = ch_h16_beg + l8i;
                const int kb  = h16 << 3;
                const int lkb = l8i << 3;
                float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+0, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+1, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+2, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+3, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s4 = {v_f32_ld_tnsr_b((int5){0, kb+4, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+4, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s5 = {v_f32_ld_tnsr_b((int5){0, kb+5, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+5, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s6 = {v_f32_ld_tnsr_b((int5){0, kb+6, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+6, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                float128 s7 = {v_f32_ld_tnsr_b((int5){0, kb+7, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+7, h, slot, 0}, s_pool_io, SW_L0CS, z0, do_ld, 0)};
                if (pending_a > 0) {
                    s0 = v_f32_mul_x2_b(s0, D_tot, D_tot); s1 = v_f32_mul_x2_b(s1, D_tot, D_tot);
                    s2 = v_f32_mul_x2_b(s2, D_tot, D_tot); s3 = v_f32_mul_x2_b(s3, D_tot, D_tot);
                    s4 = v_f32_mul_x2_b(s4, D_tot, D_tot); s5 = v_f32_mul_x2_b(s5, D_tot, D_tot);
                    s6 = v_f32_mul_x2_b(s6, D_tot, D_tot); s7 = v_f32_mul_x2_b(s7, D_tot, D_tot);
#pragma loop_unroll(1)
                    for (int j = 0; j < pending_a; ++j) {
                        const float128 dj = {gmk_d_lo[j], gmk_d_hi[j]};
                        const float64 kj_grp = gmk_rep_src_h16(gmk_ki[h_off + j], l8i);
                        GMK_WY_UPD_4_X2(s0, s1, s2, s3, 128, 129, 130, 131);
                        GMK_WY_UPD_4_X2(s4, s5, s6, s7, 132, 133, 134, 135);
                    }
                }
                if (commit_sa != 0) {
                    v_f32_st_tnsr((int5){0, kb+0, h, slot, 0}, s_pool_io, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, slot, 0}, s_pool_io, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, slot, 0}, s_pool_io, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, slot, 0}, s_pool_io, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, slot, 0}, s_pool_io, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, slot, 0}, s_pool_io, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, slot, 0}, s_pool_io, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, slot, 0}, s_pool_io, s3.v2);
                    v_f32_st_tnsr((int5){0, kb+4, h, slot, 0}, s_pool_io, s4.v1); v_f32_st_tnsr((int5){64, kb+4, h, slot, 0}, s_pool_io, s4.v2);
                    v_f32_st_tnsr((int5){0, kb+5, h, slot, 0}, s_pool_io, s5.v1); v_f32_st_tnsr((int5){64, kb+5, h, slot, 0}, s_pool_io, s5.v2);
                    v_f32_st_tnsr((int5){0, kb+6, h, slot, 0}, s_pool_io, s6.v1); v_f32_st_tnsr((int5){64, kb+6, h, slot, 0}, s_pool_io, s6.v2);
                    v_f32_st_tnsr((int5){0, kb+7, h, slot, 0}, s_pool_io, s7.v1); v_f32_st_tnsr((int5){64, kb+7, h, slot, 0}, s_pool_io, s7.v2);
                }
                gmk_s_lo[lkb + 0] = s0.v1; gmk_s_hi[lkb + 0] = s0.v2;
                gmk_s_lo[lkb + 1] = s1.v1; gmk_s_hi[lkb + 1] = s1.v2;
                gmk_s_lo[lkb + 2] = s2.v1; gmk_s_hi[lkb + 2] = s2.v2;
                gmk_s_lo[lkb + 3] = s3.v1; gmk_s_hi[lkb + 3] = s3.v2;
                gmk_s_lo[lkb + 4] = s4.v1; gmk_s_hi[lkb + 4] = s4.v2;
                gmk_s_lo[lkb + 5] = s5.v1; gmk_s_hi[lkb + 5] = s5.v2;
                gmk_s_lo[lkb + 6] = s6.v1; gmk_s_hi[lkb + 6] = s6.v2;
                gmk_s_lo[lkb + 7] = s7.v1; gmk_s_hi[lkb + 7] = s7.v2;
            }

            // Pass 2: Outer k+=2, inner 64 rows in VLM
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 2) {
                const int k1 = (k + 1 < K) ? (k + 1) : k;
                float128 p0, u0, p1, u1;
                if ((is_hi & m) != 0) {
                    p0 = (float128){gmk_p_lo[k],  gmk_p_hi[k]};
                    u0 = (float128){gmk_u_lo[k],  gmk_u_hi[k]};
                    p1 = (float128){gmk_p_lo[k1], gmk_p_hi[k1]};
                    u1 = (float128){gmk_u_lo[k1], gmk_u_hi[k1]};
                } else {
                    p0 = z128; u0 = z128; p1 = z128; u1 = z128;
                }
#pragma loop_unroll(1)
                for (int l8i = 0; l8i < 8; ++l8i) {
                    const int lkb = l8i << 3;
                    const float64 kr0 = gmk_rep_src_h16(gmk_k[h_off + k],  l8i);
                    const float64 qr0 = gmk_rep_src_h16(gmk_q[h_off + k],  l8i);
                    const float64 kr1 = gmk_rep_src_h16(gmk_k[h_off + k1], l8i);
                    const float64 qr1 = gmk_rep_src_h16(gmk_q[h_off + k1], l8i);
                    GMK_PROJ_VLM_ROW(lkb + 0, 128); GMK_PROJ_VLM_ROW(lkb + 1, 129);
                    GMK_PROJ_VLM_ROW(lkb + 2, 130); GMK_PROJ_VLM_ROW(lkb + 3, 131);
                    GMK_PROJ_VLM_ROW(lkb + 4, 132); GMK_PROJ_VLM_ROW(lkb + 5, 133);
                    GMK_PROJ_VLM_ROW(lkb + 6, 134); GMK_PROJ_VLM_ROW(lkb + 7, 135);
                }
                if (is_hi == 0) {
                    v_f32_st_tnsr((int5){0,  k,      dk_h, h, 0}, pu_buf, p0.v1);
                    v_f32_st_tnsr((int5){64, k,      dk_h, h, 0}, pu_buf, p0.v2);
                    v_f32_st_tnsr((int5){0,  8 + k,  dk_h, h, 0}, pu_buf, u0.v1);
                    v_f32_st_tnsr((int5){64, 8 + k,  dk_h, h, 0}, pu_buf, u0.v2);
                    if (k + 1 < K) {
                        v_f32_st_tnsr((int5){0,  k1,     dk_h, h, 0}, pu_buf, p1.v1);
                        v_f32_st_tnsr((int5){64, k1,     dk_h, h, 0}, pu_buf, p1.v2);
                        v_f32_st_tnsr((int5){0,  8 + k1, dk_h, h, 0}, pu_buf, u1.v1);
                        v_f32_st_tnsr((int5){64, 8 + k1, dk_h, h, 0}, pu_buf, u1.v2);
                    }
                } else {
                    gmk_p_lo[k] = p0.v1; gmk_p_hi[k] = p0.v2;
                    gmk_u_lo[k] = u0.v1; gmk_u_hi[k] = u0.v2;
                    if (k + 1 < K) {
                        gmk_p_lo[k1] = p1.v1; gmk_p_hi[k1] = p1.v2;
                        gmk_u_lo[k1] = u1.v1; gmk_u_hi[k1] = u1.v2;
                    }
                }
            }
        }
    }

    // =========================================================================
    // Unified Phase 2 + Barrier 1 (SINGLE .text copy -> fits in 32 KiB L1 I-Cache!):
    //   ph=0 (pre-Barrier 1):  TPC 16..23 run head 24+(tid-16) from VLM (hidden behind TPC 0..15!)
    //   Barrier 1:             24-TPC RMW Counter on mk_sync row 120
    //   ph=1 (post-Barrier 1): ALL 24 TPCs run head h = tid (0..23) from pu_buf!
    // =========================================================================
    const float128 nw = {v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
                         v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)};
    const int tgt = epoch * 24;

#pragma loop_unroll(1)
    for (int ph = 0; ph < 2; ++ph) {
        if ((ph | is_hi) != 0) {
            const int h    = (ph == 0) ? (24 + (tid - 16)) : tid;
            const int h_kv = h >> 1;
            if ((ph != 0) && (h_kv != cached_hkv)) {
                gmk_load_qk(qkv_in, h_kv, K, l2_eps, m4, m2, m1);
                cached_hkv = h_kv;
            }
            const int v_col = 4096 + (h << 7);
            const int z_col = h << 7;

            // Sub-loop 2a: Recurrence -> o stored in gmk_s_lo[0..K-1], gmk_s_hi[0..K-1] (ZERO VRF spills!)
            float64 D_r = 1.0f;
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const float64 kr_lo = gmk_k[k], kr_hi = gmk_k[8 + k], qr_lo = gmk_q[k], qr_hi = gmk_q[8 + k];
                float128 p_sum, u_sum;
                if (ph == 0) {
                    p_sum = (float128){gmk_p_lo[k], gmk_p_hi[k]};
                    u_sum = (float128){gmk_u_lo[k], gmk_u_hi[k]};
                } else {
                    p_sum = (float128){
                        v_f32_ld_tnsr_b((int5){0,  k,     0, h, 0}, pu_buf, SW_L0CS) + v_f32_ld_tnsr_b((int5){0,  k,     1, h, 0}, pu_buf, SW_L0CS),
                        v_f32_ld_tnsr_b((int5){64, k,     0, h, 0}, pu_buf, SW_L0CS) + v_f32_ld_tnsr_b((int5){64, k,     1, h, 0}, pu_buf, SW_L0CS)
                    };
                    u_sum = (float128){
                        v_f32_ld_tnsr_b((int5){0,  8 + k, 0, h, 0}, pu_buf, SW_L0CS) + v_f32_ld_tnsr_b((int5){0,  8 + k, 1, h, 0}, pu_buf, SW_L0CS),
                        v_f32_ld_tnsr_b((int5){64, 8 + k, 0, h, 0}, pu_buf, SW_L0CS) + v_f32_ld_tnsr_b((int5){64, 8 + k, 1, h, 0}, pu_buf, SW_L0CS)
                    };
                }
                float128 vp    = v_f32_mul_x2_b(p_sum, D_r, D_r);
                float128 o_pre = v_f32_mul_x2_b(u_sum, D_r, D_r);
#pragma loop_unroll(1)
                for (int j = 0; j < k; j += 2) {
                    const int j1 = (j + 1 < k) ? (j + 1) : j;
                    const float64 kj0_lo = gmk_k[j], kj0_hi = gmk_k[8 + j], kj1_lo = gmk_k[j1], kj1_hi = gmk_k[8 + j1];
                    float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                    float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                    float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                    float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                    GMK_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                    kk1 = v_f32_mov_b(z0, 0, kk1, (j + 1 >= k), 0);
                    qk1 = v_f32_mov_b(z0, 0, qk1, (j + 1 >= k), 0);
                    const float128 dj0 = {gmk_d_lo[j], gmk_d_hi[j]}, dj1 = {gmk_d_lo[j1], gmk_d_hi[j1]};
                    vp = v_f32_mac_x2_b(dj0, kk0, kk0, vp, 0); o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                    vp = v_f32_mac_x2_b(dj1, kk1, kk1, vp, 0); o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
                }
                const float128 v_cur = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, k, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
                const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k, 0, 0, 0}, g_in));
                const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, k, 0, 0, 0}, beta_in));
                const float64 dec_r  = gmk_exp_f32((float64)g_cur);
                float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
                GMK_ROW_SUM1(qk_rr, m4, m2, m1);
                const float64 beta_v = (float64)beta_cur;
                const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
                const float128 o     = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
                gmk_s_lo[k] = o.v1; gmk_s_hi[k] = o.v2;

                if (snap_mode == 2) {
                    v_f32_st_tnsr((int5){0,  h,      k, log_nxt, slot}, log_pool_io, delta.v1);
                    v_f32_st_tnsr((int5){64, h,      k, log_nxt, slot}, log_pool_io, delta.v2);
                    v_f32_st_tnsr((int5){0,  32 + h, k, log_nxt, slot}, log_pool_io, kr_lo);
                    v_f32_st_tnsr((int5){64, 32 + h, k, log_nxt, slot}, log_pool_io, kr_hi);
                }
#pragma loop_unroll(1)
                for (int j = 0; j < k; ++j) {
                    const float128 dj = v_f32_mul_x2_b((float128){gmk_d_lo[j], gmk_d_hi[j]}, dec_r, dec_r);
                    gmk_d_lo[j] = dj.v1; gmk_d_hi[j] = dj.v2;
                }
                gmk_d_lo[k] = delta.v1; gmk_d_hi[k] = delta.v2;
                D_r = D_r * dec_r;
            }
            if (snap_mode == 2 && h == 0) {
#pragma loop_unroll(1)
                for (int k = 0; k < K; ++k) {
                    const float64 gv = v_f32_ld_tnsr_partial_b((int5){0, k, 0, 0, 0}, g_in, 31, 0, 0, z0);
                    v_f32_st_tnsr_partial((int5){0, 64, k, log_nxt, slot}, log_pool_io, gv, 31, 0);
                }
            }

            // Sub-loop 2b: RMSNorm(o) * nw * gate(rescaled z) -> gdn_o_bf16 + pmax_v (ZERO VRF spills!)
            const float64 zws0 = v_f32_ld_tnsr_b((int5){z_col +  0, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
            const float64 zws1 = v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const float128 o = {gmk_s_lo[k], gmk_s_hi[k]};
                float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
                GMK_ROW_SUM1(sum_sq_o, m4, m2, m1);
                const float64 rrms_o = gmk_rsqrt2(sum_sq_o * inv_128 + norm_eps);
                const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){k, 0, 0, 0, 0}, in_xsc));
                const bfloat128 zb = gmk_rescale_bf128(v_bf16_ld_tnsr_b((int5){z_col, k, 0, 0, 0}, z_in, SW_L0CS), zws0, zws1, xsc);
                const float128 zf = convert_bfloat128_to_float128(zb, SW_LINEAR);
                float128 g_act = gmk_sigmoid_x2(zf);
                if (use_silu_gate != 0) {
                    g_act = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
                }
                const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
                const bfloat128 yb = convert_float128_to_bfloat128(y, SW_LINEAR);
                v_bf16_st_tnsr((int5){z_col, k, 0, 0, 0}, gdn_o_bf16, yb);

                const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(yb));
                const float64 lm = gmk_max64(v_f32_max_b(mxf.v1, mxf.v2), m4, m2, m1);
                pmax_v = v_f32_sel_eq_i32_b(il_vec, k, v_f32_max_b(pmax_v, lm), pmax_v);
            }
        }

        if (ph == 0) {
            // ---- Barrier 1: 24-TPC RMW Counter (mk_sync row 120) ----
            aso(SW_INC | SW_VPU, 1, 0);
            int5 c1c = {0, 120, 0, 0, 0};
            v_i32_st_tnsr_partial_rmw(c1c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
            __global__ int* c1p = (__global__ int*)gen_addr(c1c, mk_sync);
#pragma loop_unroll(1)
            for (int poll = 0; poll < 400000; ++poll) {
                cache_invalidate(SW_D | SW_RST_D_PREF);
                if (s_i32_ld_g(c1p) - tgt >= 0) break;
            }
        }
    }

    // ---- Barrier 2: Publish pmax_v + 24-TPC RMW Counter (mk_sync row 121) ----
    v_i32_st_tnsr((int5){0, 128 + tid, 0, 0, 0}, mk_sync, as_int64(pmax_v));
    aso(SW_INC | SW_VPU, 1, 0);
    int5 c2c = {0, 121, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(c2c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);

    if (tid >= 16) return;

    __global__ int* c2p = (__global__ int*)gen_addr(c2c, mk_sync);
#pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(c2p) - tgt >= 0) break;
    }

    // =========================================================================
    // Phase 3 (16 TPCs, tid = 0..15): 24-vec global max + parallel 256-col FP8 quant!
    // =========================================================================
    float64 gmx = as_float64(v_i32_ld_tnsr_b((int5){0, 128, 0, 0, 0}, mk_sync, SW_L0CS));
#pragma loop_unroll(4)
    for (int p = 1; p < 24; ++p) {
        gmx = v_f32_max_b(gmx, as_float64(v_i32_ld_tnsr_b((int5){0, 128 + p, 0, 0, 0}, mk_sync, SW_L0CS)));
    }
    const float64 sc_vec  = (gmx + 1e-8f) * (1.0f / 240.0f);
    const float64 inv_vec = dm_rcp(sc_vec);
    const float64 sc_rep  = gmk_rep8_all(sc_vec);
    const float64 inv_rep = gmk_rep8_all(inv_vec);

    if (tid == 0) {
#pragma loop_unroll(1)
        for (int r = 0; r < R_pad; ++r) {
            const float64 sc_r = v_f32_shuffle_b(sc_rep, (uchar256)(128 + r), 0, sc_rep);
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_sc, sc_r, 0, 0);
        }
    }

    const int col = tid << 8;
#pragma loop_unroll(1)
    for (int r = 0; r < K; ++r) {
        const float64 inv_r   = v_f32_shuffle_b(inv_rep, (uchar256)(128 + r), 0, inv_rep);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_r, inv_r});
        const bfloat128 sa    = v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, gdn_o_bf16, SW_L0CS) * inv_b;
        const bfloat128 sb    = v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, gdn_o_bf16, SW_L0CS) * inv_b;
        v_f8_st_tnsr((int5){col, r, 0, 0, 0}, out_f8, gmk_pack_pair256(sa, sb));
    }
    if (K < R_pad) {
        const minifloat256 zf8 = (minifloat256)0;
#pragma loop_unroll(1)
        for (int r = K; r < R_pad; ++r) {
            v_f8_st_tnsr((int5){col, r, 0, 0, 0}, out_f8, zf8);
        }
    }
}
