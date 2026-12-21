// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Ultra-Fast Pure-Unmasked 1-Pass E4M3 H3 Online-Softmax!
// Caller guarantees ALL S_tile columns are valid (global interior tile, k_base + S_tile - 1 <= pos0).
// Built directly on MODE=3 (~0.182 ms on 512x4096 2H HBM, ~0.145 ms with H0 in SRAM).
// Zero E4M3 0x78..0x7f Inf/NaN (hi=0.0 => u <= 118.9 <= 0x77=240.0).
// Exact 2-pass seed on first 4-row group + 4-row-group bitmask + ONE dual-sentinel V2S poll (0.4 us).
#include "m15_math_gaudi2.h"

#define M15_U1P_MAX64_X4(X0,X1,X2,X3,C4,C2,C1) do { \
    (X0)=v_f32_max_b((X0),v_f32_mov_dual_group_all_b((X0),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_dual_group_all_b((X1),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_dual_group_all_b((X2),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_dual_group_all_b((X3),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X0)=v_f32_max_b((X0),v_f32_mov_dual_group_all_b((X0),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_dual_group_all_b((X1),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_dual_group_all_b((X2),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_dual_group_all_b((X3),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X0)=v_f32_max_b((X0),v_f32_mov_group_b((X0),0xffffffff,63,0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_group_b((X1),0xffffffff,63,0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_group_b((X2),0xffffffff,63,0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_group_b((X3),0xffffffff,63,0)); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C4),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C4),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C4),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C4),0,(X3))); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C2),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C2),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C2),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C2),0,(X3))); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C1),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C1),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C1),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C1),0,(X3))); \
} while (0)

static inline void m15_u1p_st_stat(int row, int kvh, int tile_idx, int is_last,
                                   float64 mt, float64 lt, float64 log2e_sc, float64 inv_sv_v,
                                   tensor m_in, tensor l_in, tensor m_out, tensor l_out, tensor ab_out) {
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 neg_grd = (float64)(-1.0e20f);
    const int5 mlc = {0, row, kvh, 0, 0};
    float64 m_old = neg_inf, l_old = (float64)0.0f;
    if (tile_idx > 0) {
        m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
        l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
    }
    float64 m_new = v_f32_max_b(mt, m_old);
    if (is_last) m_new = v_f32_sel_less_f32_b(m_new, neg_grd, (float64)0.0f, m_new);
    const float64 alp = (tile_idx > 0) ? v_f32_sel_grt_f32_b(m_old, neg_grd, m15_exp2_le0_64((m_old - m_new) * log2e_sc), (float64)0.0f) : (float64)0.0f;
    const float64 bet = v_f32_sel_grt_f32_b(mt, neg_grd, m15_exp2_le0_64((mt - m_new) * log2e_sc), (float64)0.0f);
    const float64 l_new = v_f32_mac_b(l_old, alp, bet * lt);
    float64 a_eff = alp, b_eff = bet * inv_sv_v;
    if (is_last) {
        const float64 inv_l = m15_recip_fast64(v_f32_max_b(l_new, (float64)1.0e-30f));
        a_eff = alp * inv_l; b_eff = (bet * inv_sv_v) * inv_l;
    }
    v_f32_st_tnsr(mlc, m_out, m_new);
    v_f32_st_tnsr(mlc, l_out, l_new);
    v_f32_st_tnsr(mlc, ab_out, v_f32_sel_eq_i32_b(lanes, 1, b_eff, a_eff));
}

static inline float64 m15_u1p_exact_row(tensor scores, tensor probs_f8, int row, int kvh, int n256,
                                        bfloat128 kl_b, bfloat128 c119_b, int use_mr, float64 mr_in) {
    const float64 neg_inf = (float64)(-1.0e30f);
    const bfloat128 neg_b = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const bfloat128 zero_b = (bfloat128)0;
    float64 mt = mr_in;
    if (!use_mr) {
        bfloat128 mx = neg_b;
        #pragma loop_unroll(1)
        for (int p = 0; p < n256; ++p) {
            const int col = p << 8;
            mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col, row, kvh, 0, 0}, scores, SW_L0CS),
                                               v_bf16_ld_tnsr_b((int5){col+128, row, kvh, 0, 0}, scores, SW_L0CS)));
        }
        const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
        mt = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
    }
    const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){mt, mt});
    bfloat128 b0 = zero_b, b1 = zero_b;
    #pragma loop_unroll(1)
    for (int p = 0; p < n256; ++p) {
        const int col = p << 8;
        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col, row, kvh, 0, 0}, scores, SW_L0CS);
        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col+128, row, kvh, 0, 0}, scores, SW_L0CS);
        const uchar256 pu = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){
            v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x0, mb), kl_b, c119_b), zero_b),
            v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x1, mb), kl_b, c119_b), zero_b)}, SW_LINEAR | SW_RHNE);
        const minifloat256 pf = *(const minifloat256*)&pu;
        v_f8_st_tnsr((int5){col, row, kvh, 0, 0}, probs_f8, pf);
        const bfloat128_pair_t bp = v_convert_f8_to_bf16_all_b(pf);
        b0 += bp.v1; b1 += bp.v2;
    }
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(b0 + b1);
    return m5_r_sum64(fp.v1 + fp.v2);
}

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs_f8, tensor m_out, tensor l_out, tensor ab_out,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override, int qk_scale_bits, int inv_sv_bits)
{
    (void)pos0_d; (void)k_base; (void)window; (void)cap; (void)is_ring; (void)pos0_override; (void)ring_end_override;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int n256   = get_dim_size(scores, 0) >> 8;
    const float qk_scale = as_float(qk_scale_bits);
    const float64 inv_sv_v = (float64)as_float(inv_sv_bits);
    const float64 log2e_sc = (float64)(qk_scale * 1.4426950408889634f);
    const float inv_qk = ink_srecip(qk_scale);
    const float margin_s = 0.6f * inv_qk;
    const float lo_rng_s = 3.5f * inv_qk;
    const float kl_f     = qk_scale * 11.541560327111707f;
    const bfloat128 kl_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)kl_f, (float64)kl_f});
    const bfloat128 c119_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)118.9057f, (float64)118.9057f});
    const bfloat128 zero_b = (bfloat128)0;
    const float64 neg_inf = (float64)(-1.0e30f);
    const bfloat128 neg_b = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const uint64 il = read_lane_id_4b_b();
    const uint64 l8 = il & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);
    const int64 lanes = (int64)il;

    for (int kvh = start[1]; kvh < end[1]; ++kvh) {
        int m = start[0];
        // Handle unaligned leading rows (<= 3) via exact 2-pass.
        while (m < end[0] && (m & 3) != 0) {
            bfloat128 mx = neg_b;
            #pragma loop_unroll(1)
            for (int p = 0; p < n256; ++p) {
                const int col = p << 8;
                mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col, m, kvh, 0, 0}, scores, SW_L0CS),
                                                   v_bf16_ld_tnsr_b((int5){col+128, m, kvh, 0, 0}, scores, SW_L0CS)));
            }
            const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
            const float64 mt = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
            const float64 lt = m15_u1p_exact_row(scores, probs_f8, m, kvh, n256, kl_b, c119_b, 1, mt);
            m15_u1p_st_stat(m, kvh, tile_idx, is_last, mt, lt, log2e_sc, inv_sv_v, m_in, l_in, m_out, l_out, ab_out);
            ++m;
        }
        // Seed per-head-group m_est (stride 16 = same head across adjacent tokens!) on FIRST 16 rows (4 groups).
        float64 me0 = (float64)0.0f, me1 = (float64)0.0f, me2 = (float64)0.0f, me3 = (float64)0.0f;
        float64 first_a = (float64)0.0f, first_b = (float64)0.0f;
        const int first_r = m;
        int seeded = 0;
        for (int sg = 0; sg < 4 && (m + 3 < end[0]); ++sg) {
            float64 mt_s = neg_inf, mt_hi = neg_inf;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                bfloat128 mx = neg_b;
                #pragma loop_unroll(1)
                for (int p = 0; p < n256; ++p) {
                    const int col = p << 8;
                    mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col, m+dr, kvh, 0, 0}, scores, SW_L0CS),
                                                       v_bf16_ld_tnsr_b((int5){col+128, m+dr, kvh, 0, 0}, scores, SW_L0CS)));
                }
                const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
                mt_s = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
                mt_hi = v_f32_max_b(mt_hi, mt_s);
                const float64 lt = m15_u1p_exact_row(scores, probs_f8, m+dr, kvh, n256, kl_b, c119_b, 1, mt_s);
                m15_u1p_st_stat(m+dr, kvh, tile_idx, is_last, mt_s, lt, log2e_sc, inv_sv_v, m_in, l_in, m_out, l_out, ab_out);
            }
            if (sg == 0) {
                const float64 ab0 = v_f32_ld_tnsr_b((int5){0, m, kvh, 0, 0}, ab_out, SW_L0CS);
                first_a = v_broadcast_element_f32(ab0, 0);
                first_b = v_broadcast_element_f32(ab0, 1);
            }
            const float64 ms = mt_hi + (float64)margin_s;
            if (sg == 0) me0 = ms; else if (sg == 1) me1 = ms; else if (sg == 2) me2 = ms; else me3 = ms;
            seeded++;
            m += 4;
        }
        (void)seeded;
        // HOT LOOP: 100% pure MODE=3 with 4-slot rotating per-head-group m_est (same head every 16 rows!).
        uint64 bad_w = (uint64)0;
        const int pair_beg = m;
        for (; m + 3 < end[0]; m += 4) {
            const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){me0, me0});
            bfloat128 mx0=neg_b, mx1=neg_b, mx2=neg_b, mx3=neg_b;
            bfloat128 b0=zero_b, b1=zero_b, b2=zero_b, b3=zero_b;
            #pragma loop_unroll(1)
            for (int p = 0; p < n256; ++p) {
                const int col = p << 8;
                const bfloat128 x00 = v_bf16_ld_tnsr_b((int5){col,     m+0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x01 = v_bf16_ld_tnsr_b((int5){col+128, m+0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x10 = v_bf16_ld_tnsr_b((int5){col,     m+1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x11 = v_bf16_ld_tnsr_b((int5){col+128, m+1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x20 = v_bf16_ld_tnsr_b((int5){col,     m+2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x21 = v_bf16_ld_tnsr_b((int5){col+128, m+2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x30 = v_bf16_ld_tnsr_b((int5){col,     m+3, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 x31 = v_bf16_ld_tnsr_b((int5){col+128, m+3, kvh, 0, 0}, scores, SW_L0CS);
                mx0=v_bf16_max_b(mx0,v_bf16_max_b(x00,x01)); mx1=v_bf16_max_b(mx1,v_bf16_max_b(x10,x11));
                mx2=v_bf16_max_b(mx2,v_bf16_max_b(x20,x21)); mx3=v_bf16_max_b(mx3,v_bf16_max_b(x30,x31));
                const uchar256 pu0=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x00,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x01,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu1=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x10,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x11,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu2=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x20,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x21,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu3=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x30,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x31,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const minifloat256 pf0=*(const minifloat256*)&pu0, pf1=*(const minifloat256*)&pu1;
                const minifloat256 pf2=*(const minifloat256*)&pu2, pf3=*(const minifloat256*)&pu3;
                v_f8_st_tnsr((int5){col,m+0,kvh,0,0},probs_f8,pf0); v_f8_st_tnsr((int5){col,m+1,kvh,0,0},probs_f8,pf1);
                v_f8_st_tnsr((int5){col,m+2,kvh,0,0},probs_f8,pf2); v_f8_st_tnsr((int5){col,m+3,kvh,0,0},probs_f8,pf3);
                const bfloat128_pair_t bp0=v_convert_f8_to_bf16_all_b(pf0), bp1=v_convert_f8_to_bf16_all_b(pf1);
                const bfloat128_pair_t bp2=v_convert_f8_to_bf16_all_b(pf2), bp3=v_convert_f8_to_bf16_all_b(pf3);
                b0+=bp0.v1+bp0.v2; b1+=bp1.v1+bp1.v2; b2+=bp2.v1+bp2.v2; b3+=bp3.v1+bp3.v2;
            }
            const float64_pair_t mp0=v_convert_bf16_to_f32_all_b(mx0), mp1=v_convert_bf16_to_f32_all_b(mx1);
            const float64_pair_t mp2=v_convert_bf16_to_f32_all_b(mx2), mp3=v_convert_bf16_to_f32_all_b(mx3);
            float64 mt0=v_f32_max_b(mp0.v1,mp0.v2), mt1=v_f32_max_b(mp1.v1,mp1.v2), mt2=v_f32_max_b(mp2.v1,mp2.v2), mt3=v_f32_max_b(mp3.v1,mp3.v2);
            M15_U1P_MAX64_X4(mt0, mt1, mt2, mt3, c4m, c2m, c1m);
            const float64_pair_t f0=v_convert_bf16_to_f32_all_b(b0), f1=v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t f2=v_convert_bf16_to_f32_all_b(b2), f3=v_convert_bf16_to_f32_all_b(b3);
            float64 l0=f0.v1+f0.v2, l1=f1.v1+f1.v2, l2=f2.v1+f2.v2, l3=f3.v1+f3.v2;
            M5_SUM64_X4(l0, l1, l2, l3, c4m, c2m, c1m);
            const float64 me_r = v_convert_bf16_to_f32_all_b(mb0).v1;
            const float64 lo_rng = (float64)lo_rng_s;
            const int64 b0_i = v_i32_sel_grt_f32_b(mt0, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt0, lo_rng, (int64)1, (int64)0);
            const int64 b1_i = v_i32_sel_grt_f32_b(mt1, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt1, lo_rng, (int64)1, (int64)0);
            const int64 b2_i = v_i32_sel_grt_f32_b(mt2, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt2, lo_rng, (int64)1, (int64)0);
            const int64 b3_i = v_i32_sel_grt_f32_b(mt3, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt3, lo_rng, (int64)1, (int64)0);
            const uint64 bg = as_uint64(b0_i | b1_i | b2_i | b3_i);
            const int grp = (m - pair_beg) >> 2;
            bad_w = v_u32_sel_eq_u32_b(il, (unsigned)(4 + (grp >> 5)), bad_w | (bg << (unsigned)(grp & 31)), bad_w);
            bad_w = v_u32_sel_eq_u32_b(il, 30u, bad_w | bg, bad_w);
            me0 = me1; me1 = me2; me2 = me3; me3 = v_f32_max_b(v_f32_max_b(mt0, mt1), v_f32_max_b(mt2, mt3)) + (float64)margin_s;
            const float64 mo0 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+0,kvh,0,0},m_in,SW_L0CS) : neg_inf;
            const float64 mo1 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+1,kvh,0,0},m_in,SW_L0CS) : neg_inf;
            const float64 mo2 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+2,kvh,0,0},m_in,SW_L0CS) : neg_inf;
            const float64 mo3 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+3,kvh,0,0},m_in,SW_L0CS) : neg_inf;
            const float64 lo0 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+0,kvh,0,0},l_in,SW_L0CS) : (float64)0.0f;
            const float64 lo1 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+1,kvh,0,0},l_in,SW_L0CS) : (float64)0.0f;
            const float64 lo2 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+2,kvh,0,0},l_in,SW_L0CS) : (float64)0.0f;
            const float64 lo3 = (tile_idx>0) ? v_f32_ld_tnsr_b((int5){0,m+3,kvh,0,0},l_in,SW_L0CS) : (float64)0.0f;
            const float64 mn0=v_f32_max_b(me_r,mo0), mn1=v_f32_max_b(me_r,mo1), mn2=v_f32_max_b(me_r,mo2), mn3=v_f32_max_b(me_r,mo3);
            const float64 a0=(tile_idx>0)?m15_exp2_le0_64((mo0-mn0)*log2e_sc):(float64)0.0f, bt0=m15_exp2_le0_64((me_r-mn0)*log2e_sc);
            const float64 a1=(tile_idx>0)?m15_exp2_le0_64((mo1-mn1)*log2e_sc):(float64)0.0f, bt1=m15_exp2_le0_64((me_r-mn1)*log2e_sc);
            const float64 a2=(tile_idx>0)?m15_exp2_le0_64((mo2-mn2)*log2e_sc):(float64)0.0f, bt2=m15_exp2_le0_64((me_r-mn2)*log2e_sc);
            const float64 a3=(tile_idx>0)?m15_exp2_le0_64((mo3-mn3)*log2e_sc):(float64)0.0f, bt3=m15_exp2_le0_64((me_r-mn3)*log2e_sc);
            const float64 ln0=v_f32_mac_b(lo0,a0,bt0*l0), ln1=v_f32_mac_b(lo1,a1,bt1*l1);
            const float64 ln2=v_f32_mac_b(lo2,a2,bt2*l2), ln3=v_f32_mac_b(lo3,a3,bt3*l3);
            float64 ae0=a0,be0=bt0*inv_sv_v, ae1=a1,be1=bt1*inv_sv_v, ae2=a2,be2=bt2*inv_sv_v, ae3=a3,be3=bt3*inv_sv_v;
            if (is_last) {
                const float64 iv0=m15_recip_fast64(v_f32_max_b(ln0,(float64)1.0e-30f)), iv1=m15_recip_fast64(v_f32_max_b(ln1,(float64)1.0e-30f));
                const float64 iv2=m15_recip_fast64(v_f32_max_b(ln2,(float64)1.0e-30f)), iv3=m15_recip_fast64(v_f32_max_b(ln3,(float64)1.0e-30f));
                ae0*=iv0; be0*=iv0; ae1*=iv1; be1*=iv1; ae2*=iv2; be2*=iv2; ae3*=iv3; be3*=iv3;
            }
            v_f32_st_tnsr((int5){0,m+0,kvh,0,0},m_out,mn0); v_f32_st_tnsr((int5){0,m+0,kvh,0,0},l_out,ln0);
            v_f32_st_tnsr((int5){0,m+0,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt0,v_f32_sel_eq_i32_b(lanes,2,as_float64(b0_i),v_f32_sel_eq_i32_b(lanes,1,be0,ae0))));
            v_f32_st_tnsr((int5){0,m+1,kvh,0,0},m_out,mn1); v_f32_st_tnsr((int5){0,m+1,kvh,0,0},l_out,ln1);
            v_f32_st_tnsr((int5){0,m+1,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt1,v_f32_sel_eq_i32_b(lanes,2,as_float64(b1_i),v_f32_sel_eq_i32_b(lanes,1,be1,ae1))));
            v_f32_st_tnsr((int5){0,m+2,kvh,0,0},m_out,mn2); v_f32_st_tnsr((int5){0,m+2,kvh,0,0},l_out,ln2);
            v_f32_st_tnsr((int5){0,m+2,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt2,v_f32_sel_eq_i32_b(lanes,2,as_float64(b2_i),v_f32_sel_eq_i32_b(lanes,1,be2,ae2))));
            v_f32_st_tnsr((int5){0,m+3,kvh,0,0},m_out,mn3); v_f32_st_tnsr((int5){0,m+3,kvh,0,0},l_out,ln3);
            v_f32_st_tnsr((int5){0,m+3,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt3,v_f32_sel_eq_i32_b(lanes,2,as_float64(b3_i),v_f32_sel_eq_i32_b(lanes,1,be3,ae3))));
        }
        const int pair_end = m;
        // Trailing <= 3 rows exact 2-pass.
        while (m < end[0]) {
            bfloat128 mx = neg_b;
            #pragma loop_unroll(1)
            for (int p = 0; p < n256; ++p) {
                const int col = p << 8;
                mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col, m, kvh, 0, 0}, scores, SW_L0CS),
                                                   v_bf16_ld_tnsr_b((int5){col+128, m, kvh, 0, 0}, scores, SW_L0CS)));
            }
            const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
            const float64 mt = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
            const float64 lt = m15_u1p_exact_row(scores, probs_f8, m, kvh, n256, kl_b, c119_b, 1, mt);
            m15_u1p_st_stat(m, kvh, tile_idx, is_last, mt, lt, log2e_sc, inv_sv_v, m_in, l_in, m_out, l_out, ab_out);
            ++m;
        }
        if (pair_end > pair_beg) {
            const int5 c0 = {0, first_r, kvh, 0, 0};
            __global__ int* pm0 = (__global__ int*)gen_addr((int5){31, first_r, kvh, 0, 0}, ab_out);
            __global__ int* pm1 = (__global__ int*)gen_addr((int5){63, first_r, kvh, 0, 0}, ab_out);
            const unsigned mag0 = ((unsigned)s_i32_ld_g(pm0, SW_L0CD)) ^ 0xA5A55A5Au;
            const unsigned mag1 = ((unsigned)s_i32_ld_g(pm1, SW_L0CD)) ^ 0x5A5AA5A5u;
            uint64 u = v_u32_sel_eq_u32_b(il, 0u, as_uint64(first_a), bad_w);
            u = v_u32_sel_eq_u32_b(il, 1u, as_uint64(first_b), u);
            u = v_u32_sel_eq_u32_b(il, 31u, (uint64)mag0, u);
            u = v_u32_sel_eq_u32_b(il, 63u, (uint64)mag1, u);
            v_u32_st_tnsr(c0, ab_out, u);
            #pragma loop_unroll(1)
            for (int spin = 0; spin < 4096; ++spin) {
                cache_invalidate(SW_D | SW_RST_D_PREF);
                if ((unsigned)s_i32_ld_g(pm0, SW_L0CD) == mag0 && (unsigned)s_i32_ld_g(pm1, SW_L0CD) == mag1) break;
            }
            if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){30, first_r, kvh, 0, 0}, ab_out), SW_L0CD) != 0u) {
                const int n_grp = (pair_end - pair_beg) >> 2;
                const int n_w = (n_grp + 31) >> 5;
                #pragma loop_unroll(1)
                for (int w = 0; w < n_w; ++w) {
                    unsigned bm = (unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){4 + w, first_r, kvh, 0, 0}, ab_out), SW_L0CD);
                    int bit = 0;
                    while (bm != 0u) {
                        if (bm & 1u) {
                            const int r = pair_beg + (((w << 5) + bit) << 2);
                            for (int dr = 0; dr < 4; ++dr) {
                                const int rr = r + dr;
                                if (s_i32_ld_g((__global__ int*)gen_addr((int5){2, rr, kvh, 0, 0}, ab_out), SW_L0CD) != 0) {
                                    const float64 mr = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, rr, kvh, 0, 0}, ab_out), SW_L0CD);
                                    const float64 lr = m15_u1p_exact_row(scores, probs_f8, rr, kvh, n256, kl_b, c119_b, 1, mr);
                                    m15_u1p_st_stat(rr, kvh, tile_idx, is_last, mr, lr, log2e_sc, inv_sv_v, m_in, l_in, m_out, l_out, ab_out);
                                }
                            }
                        }
                        bm >>= 1; ++bit;
                    }
                }
            }
        }
    }
}
