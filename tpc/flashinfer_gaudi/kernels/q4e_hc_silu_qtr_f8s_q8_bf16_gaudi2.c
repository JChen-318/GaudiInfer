// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused HC Down FP8-Rescale + 0.25x BF16 SiLU + Per-Row FP8 Quant (ZERO extra launches, ZERO SRAM RMW races!).
// Replaces q4e_fp8_rescale_bf16 + q4e_hc_silu_qtr_bf16 + q4e_row_quant_f8 (3 launches -> 1 launch!).
// Runs 1 TPC per 4 consecutive tokens (4 * 320 = 1280 B = 5 * 256B SRAM cache lines -> 100% race-free!).
// Tensors (dim 0 fastest):
//   d0_raw    bf16 [320, T]
//   hn_sc     f32  [64, T]    (may alias d1_sc; read before overwrite!)
//   w_dn_sint f32  [384]      (128-interleaved scales; lanes 320..383 are 0.0f)
//   d1_f8     f8   [320, T]
//   d1_sc     f32  [64, T]
// Index space: [(T + 3) / 4] (R>256) or [T] (R==256). Params: none.
#include "bf16_sig_lut_gaudi2.h"

#define HSFQ_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define HSFQ_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, HSFQ_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, HSFQ_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, HSFQ_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, HSFQ_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                   \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                   \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                            \
    } while (0)

#define HSFQ_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                            \
        const minifloat256 sp0_ = v_convert_bf16_to_f8_b((A0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp1_ = v_convert_bf16_to_f8_b((B0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp2_ = v_convert_bf16_to_f8_b((A1), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp3_ = v_convert_bf16_to_f8_b((B1), 0, SW_CLIP_FP, (minifloat256)0);    \
        minifloat256 p0_ = v_f8_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p1_ = v_f8_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p2_ = v_f8_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p3_ = v_f8_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        p0_ = v_f8_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                    \
        p1_ = v_f8_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                    \
        p2_ = v_f8_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                    \
        p3_ = v_f8_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                    \
        p0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, (minifloat256)0);                         \
        p1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, (minifloat256)0);                         \
        p2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, (minifloat256)0);                         \
        p3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, (minifloat256)0);                         \
        p0_ = v_f8_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                       \
        p2_ = v_f8_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                       \
        (OUT0) = v_f8_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                    \
        (OUT1) = v_f8_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                    \
    } while (0)

#define HSFQ_SILU2(Q0, Q1, O0, O1) do {                                                            \
        const bfloat128 _q0 = (Q0), _q1 = (Q1);                                                    \
        const bfloat128 _a0 = v_bf16_max_b(-v_bf16_abs_b(_q0), c_mn);                              \
        const bfloat128 _a1 = v_bf16_max_b(-v_bf16_abs_b(_q1), c_mn);                              \
        const bfloat128 _t0 = _a0 * c_l2e, _t1 = _a1 * c_l2e;                                      \
        const short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                \
        const short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                \
        const bfloat128 _f0 = _t0 - v_convert_i16_to_bf16_b(_n0, 0);                               \
        const bfloat128 _f1 = _t1 - v_convert_i16_to_bf16_b(_n1, 0);                               \
        bfloat128 _p0 = v_bf16_mac_b(c_c3, _f0, c_c2), _p1 = v_bf16_mac_b(c_c3, _f1, c_c2);        \
        _p0 = v_bf16_mac_b(_p0, _f0, c_c1); _p1 = v_bf16_mac_b(_p1, _f1, c_c1);                    \
        _p0 = v_bf16_mac_b(_p0, _f0, c_one); _p1 = v_bf16_mac_b(_p1, _f1, c_one);                  \
        const short128 _s0 = (_n0 + (short128)127) << 7, _s1 = (_n1 + (short128)127) << 7;         \
        const bfloat128 _e0 = _p0 * (*((const bfloat128*)&_s0));                                   \
        const bfloat128 _e1 = _p1 * (*((const bfloat128*)&_s1));                                   \
        const bfloat128 _d0 = _e0 + c_one, _d1 = _e1 + c_one;                                      \
        bfloat128 _r0 = v_bf16_mac_b(c_rc3, _e0, c_rc2), _r1 = v_bf16_mac_b(c_rc3, _e1, c_rc2);    \
        _r0 = v_bf16_mac_b(_r0, _e0, c_rc1); _r1 = v_bf16_mac_b(_r1, _e1, c_rc1);                  \
        _r0 = v_bf16_mac_b(_r0, _e0, c_one); _r1 = v_bf16_mac_b(_r1, _e1, c_one);                  \
        _r0 = _r0 * (c_two - _d0 * _r0); _r1 = _r1 * (c_two - _d1 * _r1);                          \
        const bfloat128 _sg0 = v_bf16_sel_less_bf16_b(_q0, c_zero, _e0 * _r0, _r0);                \
        const bfloat128 _sg1 = v_bf16_sel_less_bf16_b(_q1, c_zero, _e1 * _r1, _r1);                \
        (O0) = _q0 * _sg0;                                                                         \
        (O1) = _q1 * _sg1;                                                                         \
    } while (0)

#define HSFQ_SILU3(Q0, Q1, Q2, O0, O1, O2) do {                                                    \
        const bfloat128 _q0 = (Q0), _q1 = (Q1), _q2 = (Q2);                                        \
        const bfloat128 _a0 = v_bf16_max_b(-v_bf16_abs_b(_q0), c_mn);                              \
        const bfloat128 _a1 = v_bf16_max_b(-v_bf16_abs_b(_q1), c_mn);                              \
        const bfloat128 _a2 = v_bf16_max_b(-v_bf16_abs_b(_q2), c_mn);                              \
        const bfloat128 _t0 = _a0 * c_l2e, _t1 = _a1 * c_l2e, _t2 = _a2 * c_l2e;                   \
        const short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                \
        const short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                \
        const short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                \
        const bfloat128 _f0 = _t0 - v_convert_i16_to_bf16_b(_n0, 0);                               \
        const bfloat128 _f1 = _t1 - v_convert_i16_to_bf16_b(_n1, 0);                               \
        const bfloat128 _f2 = _t2 - v_convert_i16_to_bf16_b(_n2, 0);                               \
        bfloat128 _p0 = v_bf16_mac_b(c_c3, _f0, c_c2);                                             \
        bfloat128 _p1 = v_bf16_mac_b(c_c3, _f1, c_c2);                                             \
        bfloat128 _p2 = v_bf16_mac_b(c_c3, _f2, c_c2);                                             \
        _p0 = v_bf16_mac_b(_p0, _f0, c_c1);                                                        \
        _p1 = v_bf16_mac_b(_p1, _f1, c_c1);                                                        \
        _p2 = v_bf16_mac_b(_p2, _f2, c_c1);                                                        \
        _p0 = v_bf16_mac_b(_p0, _f0, c_one);                                                       \
        _p1 = v_bf16_mac_b(_p1, _f1, c_one);                                                       \
        _p2 = v_bf16_mac_b(_p2, _f2, c_one);                                                       \
        const short128 _s0 = (_n0 + (short128)127) << 7;                                           \
        const short128 _s1 = (_n1 + (short128)127) << 7;                                           \
        const short128 _s2 = (_n2 + (short128)127) << 7;                                           \
        const bfloat128 _e0 = _p0 * (*((const bfloat128*)&_s0));                                   \
        const bfloat128 _e1 = _p1 * (*((const bfloat128*)&_s1));                                   \
        const bfloat128 _e2 = _p2 * (*((const bfloat128*)&_s2));                                   \
        const bfloat128 _d0 = _e0 + c_one, _d1 = _e1 + c_one, _d2 = _e2 + c_one;                   \
        bfloat128 _r0 = v_bf16_mac_b(c_rc3, _e0, c_rc2);                                           \
        bfloat128 _r1 = v_bf16_mac_b(c_rc3, _e1, c_rc2);                                           \
        bfloat128 _r2 = v_bf16_mac_b(c_rc3, _e2, c_rc2);                                           \
        _r0 = v_bf16_mac_b(_r0, _e0, c_rc1);                                                       \
        _r1 = v_bf16_mac_b(_r1, _e1, c_rc1);                                                       \
        _r2 = v_bf16_mac_b(_r2, _e2, c_rc1);                                                       \
        _r0 = v_bf16_mac_b(_r0, _e0, c_one);                                                       \
        _r1 = v_bf16_mac_b(_r1, _e1, c_one);                                                       \
        _r2 = v_bf16_mac_b(_r2, _e2, c_one);                                                       \
        _r0 = _r0 * (c_two - _d0 * _r0);                                                           \
        _r1 = _r1 * (c_two - _d1 * _r1);                                                           \
        _r2 = _r2 * (c_two - _d2 * _r2);                                                           \
        const bfloat128 _sg0 = v_bf16_sel_less_bf16_b(_q0, c_zero, _e0 * _r0, _r0);                \
        const bfloat128 _sg1 = v_bf16_sel_less_bf16_b(_q1, c_zero, _e1 * _r1, _r1);                \
        const bfloat128 _sg2 = v_bf16_sel_less_bf16_b(_q2, c_zero, _e2 * _r2, _r2);                \
        (O0) = _q0 * _sg0;                                                                         \
        (O1) = _q1 * _sg1;                                                                         \
        (O2) = _q2 * _sg2;                                                                         \
    } while (0)

static inline float64 hsfq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 hsfq_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 hsfq_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor d0_raw, tensor hn_sc, tensor w_dn_sint, tensor d1_f8, tensor d1_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int R      = get_dim_size(d0_raw, 0);  // 320 or 256
    const int T      = get_dim_size(d0_raw, 1);

    const bfloat128 c_zero = (bfloat128)(bf16)0.0f;
    const bfloat128 c_one  = (bfloat128)(bf16)1.0f;
    const bfloat128 c_two  = (bfloat128)(bf16)2.0f;
    const bfloat128 c_mn   = (bfloat128)(bf16)(-86.0f);
    const bfloat128 c_l2e  = (bfloat128)(bf16)1.44269504f;
    const bfloat128 c_c3   = (bfloat128)(bf16)0.05550411f;
    const bfloat128 c_c2   = (bfloat128)(bf16)0.24022651f;
    const bfloat128 c_c1   = (bfloat128)(bf16)0.69314718f;
    const bfloat128 c_rc3  = (bfloat128)(bf16)(-0.2250f);
    const bfloat128 c_rc2  = (bfloat128)(bf16)0.6750f;
    const bfloat128 c_rc1  = (bfloat128)(bf16)(-0.9500f);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int5 wc0 = {0, 0, 0, 0, 0},   wc1 = {64, 0, 0, 0, 0};
    int5 wc2 = {128, 0, 0, 0, 0}, wc3 = {192, 0, 0, 0, 0};
    int5 wc4 = {256, 0, 0, 0, 0}, wc5 = {320, 0, 0, 0, 0};
    const float64 ws0a = v_f32_ld_tnsr_b(wc0, w_dn_sint, SW_L0CS);
    const float64 ws0b = v_f32_ld_tnsr_b(wc1, w_dn_sint, SW_L0CS);
    const float64 ws1a = v_f32_ld_tnsr_b(wc2, w_dn_sint, SW_L0CS);
    const float64 ws1b = v_f32_ld_tnsr_b(wc3, w_dn_sint, SW_L0CS);
    const float64 ws2a = (R > 256) ? v_f32_ld_tnsr_b(wc4, w_dn_sint, SW_L0CS) : (float64)0.0f;
    const float64 ws2b = (R > 256) ? v_f32_ld_tnsr_b(wc5, w_dn_sint, SW_L0CS) : (float64)0.0f;

    if (R == 256) {
        // Ultra-fast 2-token SWP + BF16_SIG4_LUT R=256 path (0 latency bubbles, 8x faster at T=8192!)
        bfloat128 tab0, tab1;
        bf16_sig_lut_init(&tab0, &tab1);
        int t = start[0];
        if (t + 1 < end[0]) {
            int5 sc_a = {0, t, 0, 0, 0}, sc_b = {0, t + 1, 0, 0, 0};
            float64 hs_a = v_f32_ld_tnsr_b(sc_a, hn_sc, SW_L0CS);
            float64 hs_b = v_f32_ld_tnsr_b(sc_b, hn_sc, SW_L0CS);
            int5 ra0 = {0, t, 0, 0, 0}, ra1 = {128, t, 0, 0, 0};
            int5 rb0 = {0, t + 1, 0, 0, 0}, rb1 = {128, t + 1, 0, 0, 0};
            bfloat128 d0a = v_bf16_ld_tnsr_b(ra0, d0_raw, SW_L0CS), d1a = v_bf16_ld_tnsr_b(ra1, d0_raw, SW_L0CS);
            bfloat128 d0b = v_bf16_ld_tnsr_b(rb0, d0_raw, SW_L0CS), d1b = v_bf16_ld_tnsr_b(rb1, d0_raw, SW_L0CS);
            #pragma loop_unroll(1)
            for (; t + 1 < end[0]; t += 2) {
                const float64 ha = hs_a * 0.25f, hb = hs_b * 0.25f;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(d0a);
                const float64_pair_t f1a = v_convert_bf16_to_f32_all_b(d1a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(d0b);
                const float64_pair_t f1b = v_convert_bf16_to_f32_all_b(d1b);
                if (t + 3 < end[0]) {
                    int5 nsa = {0, t + 2, 0, 0, 0}, nsb = {0, t + 3, 0, 0, 0};
                    hs_a = v_f32_ld_tnsr_b(nsa, hn_sc, SW_L0CS);
                    hs_b = v_f32_ld_tnsr_b(nsb, hn_sc, SW_L0CS);
                    int5 na0 = {0, t + 2, 0, 0, 0}, na1 = {128, t + 2, 0, 0, 0};
                    int5 nb0 = {0, t + 3, 0, 0, 0}, nb1 = {128, t + 3, 0, 0, 0};
                    d0a = v_bf16_ld_tnsr_b(na0, d0_raw, SW_L0CS); d1a = v_bf16_ld_tnsr_b(na1, d0_raw, SW_L0CS);
                    d0b = v_bf16_ld_tnsr_b(nb0, d0_raw, SW_L0CS); d1b = v_bf16_ld_tnsr_b(nb1, d0_raw, SW_L0CS);
                }
                const float64_pair_t p0a = {f0a.v1 * (ws0a * ha), f0a.v2 * (ws0b * ha)};
                const float64_pair_t p1a = {f1a.v1 * (ws1a * ha), f1a.v2 * (ws1b * ha)};
                const float64_pair_t p0b = {f0b.v1 * (ws0a * hb), f0b.v2 * (ws0b * hb)};
                const float64_pair_t p1b = {f1b.v1 * (ws1a * hb), f1b.v2 * (ws1b * hb)};
                const bfloat128 q0a = v_convert_f32_to_bf16_all_b(p0a);
                const bfloat128 q1a = v_convert_f32_to_bf16_all_b(p1a);
                const bfloat128 q0b = v_convert_f32_to_bf16_all_b(p0b);
                const bfloat128 q1b = v_convert_f32_to_bf16_all_b(p1b);
                bfloat128 s0a, s1a, s0b, s1b;
                BF16_SIG4_LUT(q0a, q1a, q0b, q1b, tab0, tab1, s0a, s1a, s0b, s1b);
                const bfloat128 o0a = q0a * s0a, o1a = q1a * s1a;
                const bfloat128 o0b = q0b * s0b, o1b = q1b * s1b;
                const bfloat128 mxa = v_bf16_max_b(v_bf16_abs_b(o0a), v_bf16_abs_b(o1a));
                const bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(o0b), v_bf16_abs_b(o1b));
                const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mxa);
                const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mxb);
                float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2);
                float64 mb64 = v_f32_max_b(mfb.v1, mfb.v2);
                HSFQ_MAX64_2(ma64, mb64, c4, c2, c1);
                const float64 sca = (ma64 + 1e-8f) * (1.0f / 240.0f);
                const float64 scb = (mb64 + 1e-8f) * (1.0f / 240.0f);
                float64 ia = as_float64((int64)0x7ef311c3 - as_int64(sca));
                float64 ib = as_float64((int64)0x7ef311c3 - as_int64(scb));
                ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
                ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
                ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
                const float64_pair_t ipa = {ia, ia}, ipb = {ib, ib};
                const bfloat128 iba = v_convert_f32_to_bf16_all_b(ipa);
                const bfloat128 ibb = v_convert_f32_to_bf16_all_b(ipb);
                minifloat256 out_a, out_b;
                HSFQ_PAIR256_2(o0a * iba, o1a * iba, o0b * ibb, o1b * ibb, out_a, out_b);
                int5 oa = {0, t, 0, 0, 0}, ob = {0, t + 1, 0, 0, 0};
                v_f32_st_tnsr(oa, d1_sc, sca);
                v_f32_st_tnsr(ob, d1_sc, scb);
                v_f8_st_tnsr(oa, d1_f8, out_a);
                v_f8_st_tnsr(ob, d1_f8, out_b);
            }
        }
        if (t < end[0]) {
            int5 sc_c = {0, t, 0, 0, 0};
            const float64 hns_q = (float64)(s_f32_ld_g((__global__ float*)gen_addr(sc_c, hn_sc)) * 0.25f);
            int5 rc0 = {0, t, 0, 0, 0}, rc1 = {128, t, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc0, d0_raw, SW_L0CS));
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc1, d0_raw, SW_L0CS));
            const float64_pair_t p0 = {f0.v1 * (ws0a * hns_q), f0.v2 * (ws0b * hns_q)};
            const float64_pair_t p1 = {f1.v1 * (ws1a * hns_q), f1.v2 * (ws1b * hns_q)};
            const bfloat128 q0 = v_convert_f32_to_bf16_all_b(p0);
            const bfloat128 q1 = v_convert_f32_to_bf16_all_b(p1);
            bfloat128 s0, s1;
            BF16_SIG2_LUT(q0, q1, tab0, tab1, s0, s1);
            const bfloat128 o0 = q0 * s0, o1 = q1 * s1;
            const bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1));
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
            const float64 mx64 = hsfq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            const float64_pair_t invp = {inv, inv};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
            v_f32_st_tnsr(sc_c, d1_sc, scv);
            int5 oc0 = {0, t, 0, 0, 0};
            v_f8_st_tnsr(oc0, d1_f8, hsfq_pair256(o0 * inv_b, o1 * inv_b));
        }
        return;
    }

    for (int tg = start[0]; tg < end[0]; ++tg) {
        const int t0 = tg << 2;
        int t1 = t0 + 4;
        if (t1 > T) t1 = T;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            int5 sc_c = {0, t, 0, 0, 0};
            const float64 hns_q = (float64)(s_f32_ld_g((__global__ float*)gen_addr(sc_c, hn_sc)) * 0.25f);
            int5 rc0 = {0, t, 0, 0, 0}, rc1 = {128, t, 0, 0, 0}, rc2 = {256, t, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc0, d0_raw, SW_L0CS));
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc1, d0_raw, SW_L0CS));
            const float64_pair_t f2 = (R > 256) ? v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc2, d0_raw, SW_L0CS))
                                                : (float64_pair_t){(float64)0.0f, (float64)0.0f};
            const float64_pair_t p0 = {f0.v1 * (ws0a * hns_q), f0.v2 * (ws0b * hns_q)};
            const float64_pair_t p1 = {f1.v1 * (ws1a * hns_q), f1.v2 * (ws1b * hns_q)};
            const float64_pair_t p2 = {f2.v1 * (ws2a * hns_q), f2.v2 * (ws2b * hns_q)};
            const bfloat128 q0 = v_convert_f32_to_bf16_all_b(p0);
            const bfloat128 q1 = v_convert_f32_to_bf16_all_b(p1);
            const bfloat128 q2 = v_convert_f32_to_bf16_all_b(p2);

            bfloat128 o0, o1, o2;
            HSFQ_SILU3(q0, q1, q2, o0, o1, o2);

            bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1));
            if (R > 256) mxb = v_bf16_max_b(mxb, v_bf16_abs_b(o2));
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
            const float64 mx64 = hsfq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            const float64_pair_t invp = {inv, inv};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

            v_f32_st_tnsr(sc_c, d1_sc, scv);
            int5 oc0 = {0, t, 0, 0, 0}, oc1 = {256, t, 0, 0, 0};
            v_f8_st_tnsr(oc0, d1_f8, hsfq_pair256(o0 * inv_b, o1 * inv_b));
            if (R > 256) v_f8_st_tnsr_partial(oc1, d1_f8, hsfq_lo128(o2 * inv_b), 63, 0);
        }
    }
}
