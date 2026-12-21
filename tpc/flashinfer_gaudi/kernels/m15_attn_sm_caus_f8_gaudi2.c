// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Compact Zero-Spill 4-Row Causal (Non-Ring) 2-Pass BF16 -> FP8 E4M3 Online-Softmax.
// Handles all diagonal global tiles and pos0=0 local tiles (is_ring=0, window=0 or window>=q_pos+1).
// Grid: [Mq/4, 2]. Same 8-tensor / 10-SRF ABI as m15_attn_sm_tile_f8_gaudi2.c.
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_sc_vlm[4][32];  // 32 KiB VLM (4 rows x S_tile<=4096)

#define M15_SC_MAX64_X4(X0, X1, X2, X3, C4, C2, C1) do { \
    (X0) = v_f32_max_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (X1) = v_f32_max_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (X2) = v_f32_max_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (X3) = v_f32_max_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (X0) = v_f32_max_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (X1) = v_f32_max_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (X2) = v_f32_max_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (X3) = v_f32_max_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (X0) = v_f32_max_b((X0), v_f32_mov_group_b((X0), 0xffffffff, 63, 0)); \
    (X1) = v_f32_max_b((X1), v_f32_mov_group_b((X1), 0xffffffff, 63, 0)); \
    (X2) = v_f32_max_b((X2), v_f32_mov_group_b((X2), 0xffffffff, 63, 0)); \
    (X3) = v_f32_max_b((X3), v_f32_mov_group_b((X3), 0xffffffff, 63, 0)); \
    (X0) = v_f32_max_b((X0), v_f32_shuffle_b((X0), (C4), 0, (X0))); \
    (X1) = v_f32_max_b((X1), v_f32_shuffle_b((X1), (C4), 0, (X1))); \
    (X2) = v_f32_max_b((X2), v_f32_shuffle_b((X2), (C4), 0, (X2))); \
    (X3) = v_f32_max_b((X3), v_f32_shuffle_b((X3), (C4), 0, (X3))); \
    (X0) = v_f32_max_b((X0), v_f32_shuffle_b((X0), (C2), 0, (X0))); \
    (X1) = v_f32_max_b((X1), v_f32_shuffle_b((X1), (C2), 0, (X1))); \
    (X2) = v_f32_max_b((X2), v_f32_shuffle_b((X2), (C2), 0, (X2))); \
    (X3) = v_f32_max_b((X3), v_f32_shuffle_b((X3), (C2), 0, (X3))); \
    (X0) = v_f32_max_b((X0), v_f32_shuffle_b((X0), (C1), 0, (X0))); \
    (X1) = v_f32_max_b((X1), v_f32_shuffle_b((X1), (C1), 0, (X1))); \
    (X2) = v_f32_max_b((X2), v_f32_shuffle_b((X2), (C1), 0, (X2))); \
    (X3) = v_f32_max_b((X3), v_f32_shuffle_b((X3), (C1), 0, (X3))); \
} while (0)

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs_f8, tensor m_out, tensor l_out, tensor ab_out,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override, int qk_scale_bits, int inv_sv_bits)
{
    (void)window; (void)cap; (void)is_ring; (void)ring_end_override;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_tile = get_dim_size(scores, 0);
    const int n128   = S_tile >> 7;
    const int n256   = (S_tile + 255) >> 8;
    const int pos0 = (pos0_override >= 0) ? pos0_override
                   : (s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d)) +
                      (pos0_override == -1 ? 0 : (-pos0_override - 2)));
    const float qk_scale = as_float(qk_scale_bits);
    const float inv_sv   = as_float(inv_sv_bits);
    const float kl_f     = qk_scale * 11.541560327111707f;
    const float log2e_f  = qk_scale * 1.4426950408889634f;
    const bfloat128 kl_b   = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)kl_f, (float64)kl_f});
    const bfloat128 c119_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)118.9057f, (float64)118.9057f});
    const bfloat128 zero_b = (bfloat128)0;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float64 neg_inf  = (float64)(-1.0e30f);
    const bfloat128 neg_b  = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);

    for (int kvh = start[1]; kvh < end[1]; ++kvh) {
        for (int mg = start[0]; mg < end[0]; ++mg) {
            const int m = mg << 2;
            const int q_pos = pos0 + (mg >> 2);
            const int valid_hi = q_pos - k_base;
            int g_end = (valid_hi < 0) ? 0 : ((valid_hi >> 7) + 1);
            if (g_end > n128) g_end = n128;
            if (g_end == 0) {
                #pragma loop_unroll(1)
                for (int p = 0; p < n256; ++p) {
                    const int col = p << 8;
                    v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8);
                }
                const int64 lanes = (int64)read_lane_id_4b_b();
                #pragma loop_unroll(4)
                for (int r = 0; r < 4; ++r) {
                    int5 mlc = {0, m + r, kvh, 0, 0};
                    float64 m_old = neg_inf, l_old = (float64)0.0f;
                    if (tile_idx > 0) {
                        m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                        l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
                    }
                    float64 m_new = is_last ? v_f32_sel_less_f32_b(m_old, (float64)(-1.0e20f), (float64)0.0f, m_old) : m_old;
                    float64 alp = (tile_idx > 0) ? (float64)1.0f : (float64)0.0f;
                    if (is_last) alp = (tile_idx == 0) ? (float64)0.0f : (alp * m15_recip_fast64(v_f32_max_b(l_old, (float64)1.0e-30f)));
                    v_f32_st_tnsr(mlc, m_out, m_new);
                    v_f32_st_tnsr(mlc, l_out, l_old);
                    v_f32_st_tnsr(mlc, ab_out, v_f32_sel_eq_i32_b(lanes, 1, (float64)0.0f, alp));
                }
                continue;
            }
            const int u_end = ((k_base + ((g_end - 1) << 7) + 127) > q_pos) ? (g_end - 1) : g_end;
            bfloat128 mx0 = neg_b, mx1 = neg_b, mx2 = neg_b, mx3 = neg_b;
            int g = 0;
            #pragma loop_unroll(1)
            for (; g + 3 < u_end; g += 4) {
                const int col0 = g << 7;
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){col0 + 0,   m + 0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){col0 + 0,   m + 1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){col0 + 0,   m + 2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){col0 + 0,   m + 3, kvh, 0, 0}, scores, SW_L0CS);
                m15_sc_vlm[0][g + 0] = a0; m15_sc_vlm[1][g + 0] = a1; m15_sc_vlm[2][g + 0] = a2; m15_sc_vlm[3][g + 0] = a3;
                mx0 = v_bf16_max_b(mx0, a0); mx1 = v_bf16_max_b(mx1, a1); mx2 = v_bf16_max_b(mx2, a2); mx3 = v_bf16_max_b(mx3, a3);
                const bfloat128 b0_ = v_bf16_ld_tnsr_b((int5){col0 + 128, m + 0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 b1_ = v_bf16_ld_tnsr_b((int5){col0 + 128, m + 1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 b2_ = v_bf16_ld_tnsr_b((int5){col0 + 128, m + 2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 b3_ = v_bf16_ld_tnsr_b((int5){col0 + 128, m + 3, kvh, 0, 0}, scores, SW_L0CS);
                m15_sc_vlm[0][g + 1] = b0_; m15_sc_vlm[1][g + 1] = b1_; m15_sc_vlm[2][g + 1] = b2_; m15_sc_vlm[3][g + 1] = b3_;
                mx0 = v_bf16_max_b(mx0, b0_); mx1 = v_bf16_max_b(mx1, b1_); mx2 = v_bf16_max_b(mx2, b2_); mx3 = v_bf16_max_b(mx3, b3_);
                const bfloat128 c0_ = v_bf16_ld_tnsr_b((int5){col0 + 256, m + 0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 c1_ = v_bf16_ld_tnsr_b((int5){col0 + 256, m + 1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 c2_ = v_bf16_ld_tnsr_b((int5){col0 + 256, m + 2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 c3_ = v_bf16_ld_tnsr_b((int5){col0 + 256, m + 3, kvh, 0, 0}, scores, SW_L0CS);
                m15_sc_vlm[0][g + 2] = c0_; m15_sc_vlm[1][g + 2] = c1_; m15_sc_vlm[2][g + 2] = c2_; m15_sc_vlm[3][g + 2] = c3_;
                mx0 = v_bf16_max_b(mx0, c0_); mx1 = v_bf16_max_b(mx1, c1_); mx2 = v_bf16_max_b(mx2, c2_); mx3 = v_bf16_max_b(mx3, c3_);
                const bfloat128 d0_ = v_bf16_ld_tnsr_b((int5){col0 + 384, m + 0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 d1_ = v_bf16_ld_tnsr_b((int5){col0 + 384, m + 1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 d2_ = v_bf16_ld_tnsr_b((int5){col0 + 384, m + 2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 d3_ = v_bf16_ld_tnsr_b((int5){col0 + 384, m + 3, kvh, 0, 0}, scores, SW_L0CS);
                m15_sc_vlm[0][g + 3] = d0_; m15_sc_vlm[1][g + 3] = d1_; m15_sc_vlm[2][g + 3] = d2_; m15_sc_vlm[3][g + 3] = d3_;
                mx0 = v_bf16_max_b(mx0, d0_); mx1 = v_bf16_max_b(mx1, d1_); mx2 = v_bf16_max_b(mx2, d2_); mx3 = v_bf16_max_b(mx3, d3_);
            }
            #pragma loop_unroll(1)
            for (; g < u_end; ++g) {
                const int col0 = g << 7;
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){col0, m + 0, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){col0, m + 1, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){col0, m + 2, kvh, 0, 0}, scores, SW_L0CS);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){col0, m + 3, kvh, 0, 0}, scores, SW_L0CS);
                m15_sc_vlm[0][g] = v0; m15_sc_vlm[1][g] = v1;
                m15_sc_vlm[2][g] = v2; m15_sc_vlm[3][g] = v3;
                mx0 = v_bf16_max_b(mx0, v0); mx1 = v_bf16_max_b(mx1, v1);
                mx2 = v_bf16_max_b(mx2, v2); mx3 = v_bf16_max_b(mx3, v3);
            }
            if (u_end < g_end) {
                const int col0 = u_end << 7;
                const int64 ev_off = ((int64)read_lane_id_4b_b()) << 1;
                const bool64 ve = v_i32_cmp_leq_b(ev_off + k_base + col0, q_pos);
                const bool64 vo = v_i32_cmp_leq_b(ev_off + 1 + k_base + col0, q_pos);
                #pragma loop_unroll(1)
                for (int r = 0; r < 4; ++r) {
                    float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + r, kvh, 0, 0}, scores, SW_L0CS));
                    p.v1 = v_f32_mov_vb(p.v1, 0, neg_inf, ve, 0);
                    p.v2 = v_f32_mov_vb(p.v2, 0, neg_inf, vo, 0);
                    const bfloat128 vb = v_convert_f32_to_bf16_all_b(p);
                    m15_sc_vlm[r][u_end] = vb;
                    if (r == 0) mx0 = v_bf16_max_b(mx0, vb);
                    else if (r == 1) mx1 = v_bf16_max_b(mx1, vb);
                    else if (r == 2) mx2 = v_bf16_max_b(mx2, vb);
                    else mx3 = v_bf16_max_b(mx3, vb);
                }
            }
            if (g_end & 1) {
                m15_sc_vlm[0][g_end] = neg_b; m15_sc_vlm[1][g_end] = neg_b;
                m15_sc_vlm[2][g_end] = neg_b; m15_sc_vlm[3][g_end] = neg_b;
            }
            const float64_pair_t mp0 = v_convert_bf16_to_f32_all_b(mx0), mp1 = v_convert_bf16_to_f32_all_b(mx1);
            const float64_pair_t mp2 = v_convert_bf16_to_f32_all_b(mx2), mp3 = v_convert_bf16_to_f32_all_b(mx3);
            float64 mt0 = v_f32_max_b(mp0.v1, mp0.v2), mt1 = v_f32_max_b(mp1.v1, mp1.v2);
            float64 mt2 = v_f32_max_b(mp2.v1, mp2.v2), mt3 = v_f32_max_b(mp3.v1, mp3.v2);
            M15_SC_MAX64_X4(mt0, mt1, mt2, mt3, c4m, c2m, c1m);
            const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt0, mt0});
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt1, mt1});
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt2, mt2});
            const bfloat128 mb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt3, mt3});
            const int p_end = (g_end + 1) >> 1;
            bfloat128 b0 = zero_b, b1 = zero_b, b2 = zero_b, b3 = zero_b;
            #pragma loop_unroll(1)
            for (int p = 0; p < p_end; ++p) {
                const int col = p << 8, g0 = p << 1;
                const bfloat128 u00 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[0][g0], mb0), kl_b, c119_b), zero_b);
                const bfloat128 u01 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[0][g0+1], mb0), kl_b, c119_b), zero_b);
                const bfloat128 u10 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[1][g0], mb1), kl_b, c119_b), zero_b);
                const bfloat128 u11 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[1][g0+1], mb1), kl_b, c119_b), zero_b);
                const bfloat128 u20 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[2][g0], mb2), kl_b, c119_b), zero_b);
                const bfloat128 u21 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[2][g0+1], mb2), kl_b, c119_b), zero_b);
                const bfloat128 u30 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[3][g0], mb3), kl_b, c119_b), zero_b);
                const bfloat128 u31 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sc_vlm[3][g0+1], mb3), kl_b, c119_b), zero_b);
                const uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u00, u01}, SW_LINEAR | SW_RHNE);
                const uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u10, u11}, SW_LINEAR | SW_RHNE);
                const uchar256 pu2 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u20, u21}, SW_LINEAR | SW_RHNE);
                const uchar256 pu3 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u30, u31}, SW_LINEAR | SW_RHNE);
                const minifloat256 pf0 = *(const minifloat256*)&pu0;
                const minifloat256 pf1 = *(const minifloat256*)&pu1;
                const minifloat256 pf2 = *(const minifloat256*)&pu2;
                const minifloat256 pf3 = *(const minifloat256*)&pu3;
                v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, pf0);
                v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, pf1);
                v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, pf2);
                v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, pf3);
                const bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0);
                const bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1);
                const bfloat128_pair_t bp2 = v_convert_f8_to_bf16_all_b(pf2);
                const bfloat128_pair_t bp3 = v_convert_f8_to_bf16_all_b(pf3);
                b0 += bp0.v1 + bp0.v2; b1 += bp1.v1 + bp1.v2;
                b2 += bp2.v1 + bp2.v2; b3 += bp3.v1 + bp3.v2;
            }
            #pragma loop_unroll(1)
            for (int pz = p_end; pz < n256; ++pz) {
                const int col = pz << 8;
                v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8);
                v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8);
                v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8);
                v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8);
            }
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0), f1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2), f3 = v_convert_bf16_to_f32_all_b(b3);
            float64 l0 = f0.v1 + f0.v2, l1 = f1.v1 + f1.v2, l2 = f2.v1 + f2.v2, l3 = f3.v1 + f3.v2;
            M5_SUM64_X4(l0, l1, l2, l3, c4m, c2m, c1m);
            const int64 lanes = (int64)read_lane_id_4b_b();
            if (is_last && tile_idx == 0) {
                v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l0, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
                v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l1, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
                v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l2, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
                v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l3, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
            } else {
                const float64 mts[4] = {mt0, mt1, mt2, mt3};
                const float64 lts[4] = {l0, l1, l2, l3};
                const float64 log2e_sc = (float64)log2e_f;
                #pragma loop_unroll(4)
                for (int r = 0; r < 4; ++r) {
                    int5 mlc = {0, m + r, kvh, 0, 0};
                    float64 m_old = neg_inf, l_old = (float64)0.0f;
                    if (tile_idx > 0) {
                        m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                        l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
                    }
                    float64 m_new = v_f32_max_b(mts[r], m_old);
                    const float64 alp = (tile_idx > 0) ? v_f32_sel_grt_f32_b(m_old, (float64)(-1.0e20f), m15_exp2_le0_64((m_old - m_new) * log2e_sc), (float64)0.0f) : (float64)0.0f;
                    const float64 bet = v_f32_sel_grt_f32_b(mts[r], (float64)(-1.0e20f), m15_exp2_le0_64((mts[r] - m_new) * log2e_sc), (float64)0.0f);
                    const float64 l_new = v_f32_mac_b(l_old, alp, bet * lts[r]);
                    float64 a_eff = alp, b_eff = bet * inv_sv;
                    if (is_last) {
                        m_new = v_f32_sel_less_f32_b(m_new, (float64)(-1.0e20f), (float64)0.0f, m_new);
                        const float64 inv_l = m15_recip_fast64(v_f32_max_b(l_new, (float64)1.0e-30f));
                        a_eff = alp * inv_l;
                        b_eff = b_eff * inv_l;
                    }
                    v_f32_st_tnsr(mlc, m_out, m_new);
                    v_f32_st_tnsr(mlc, l_out, l_new);
                    v_f32_st_tnsr(mlc, ab_out, v_f32_sel_eq_i32_b(lanes, 1, b_eff, a_eff));
                }
            }
        }
    }
}
