// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Fast Zero-Spill 4-Row Wrapped-Ring Local-SWA 2-Pass BF16 -> FP8 E4M3 Softmax.
// Flat unnested branchless loops (u4 Pass 1, u2 Pass 2) -> skips m_in/l_in/m_out/l_out!
// Grid: [Mq/4, 2]. Same 8-tensor / 10-SRF ABI as m15_attn_sm_tile_f8_gaudi2.c.
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_sw_vlm[4][32];  // 32 KiB VLM (4 rows x cap<=4096)

#define M15_SW_MAX64_X4(X0, X1, X2, X3, C4, C2, C1) do { \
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

static inline float64 m15_sw_mask_r(float64 val, float64 neg_inf, int64 col,
                                    int q_pos, int window, int cap, int base_p, int ep_m, int mask_c) {
    const int64 k = base_p + ((col - ep_m + cap) & mask_c);
    val = v_f32_mov_vb(val, 0, neg_inf, v_i32_cmp_leq_b(k, q_pos), 0);
    return v_f32_mov_vb(val, 0, neg_inf, v_i32_cmp_less_b(q_pos - k, window), 0);
}

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs_f8, tensor m_out, tensor l_out, tensor ab_out,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override, int qk_scale_bits, int inv_sv_bits)
{
    (void)m_in; (void)l_in; (void)m_out; (void)l_out; (void)k_base;
    (void)tile_idx; (void)is_last; (void)is_ring;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_tile = get_dim_size(scores, 0);
    const int T      = get_dim_size(scores, 1) >> 4;
    const int n128   = S_tile >> 7;
    const int n256   = S_tile >> 8;
    const int pos0 = (pos0_override >= 0) ? pos0_override
                   : (s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d)) +
                      (pos0_override == -1 ? 0 : (-pos0_override - 2)));
    const int end_p = ring_end_override >= 0 ? ring_end_override : (pos0 + T);
    const float qk_scale = as_float(qk_scale_bits);
    const float inv_sv   = as_float(inv_sv_bits);
    const float kl_f     = qk_scale * 11.541560327111707f;
    const bfloat128 kl_b   = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)kl_f, (float64)kl_f});
    const bfloat128 c119_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)118.9057f, (float64)118.9057f});
    const bfloat128 zero_b = (bfloat128)0;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float64 neg_inf  = (float64)(-1.0e30f);
    const bfloat128 neg_b  = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const int64 lanes  = (int64)read_lane_id_4b_b();
    const int64 ev_off = lanes << 1;
    const int64 od_off = ev_off + 1;
    const int mask_c = cap - 1;
    const int base_p = end_p - cap;
    const int ep_m   = end_p & mask_c;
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
            const int r_lo = ((q_pos - window + 1) > base_p) ? (q_pos - window + 1 - base_p) : 0;
            const int r_hi = ((q_pos - base_p) < cap) ? (q_pos - base_p) : (cap - 1);
            if (r_hi < r_lo) {
                #pragma loop_unroll(1)
                for (int p = 0; p < n256; ++p) {
                    const int col = p << 8;
                    v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8);
                    v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8);
                }
                v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, ab_out, (float64)0.0f);
                v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, ab_out, (float64)0.0f);
                v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, ab_out, (float64)0.0f);
                v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, ab_out, (float64)0.0f);
                continue;
            }
            int g1_beg = 0, g1_end = n128, u1_beg = 0, u1_end = n128;
            int g2_beg = n128, g2_end = n128, u2_beg = n128, u2_end = n128;
            if ((r_hi - r_lo + 1) < cap) {
                const int w_a = (r_lo + ep_m) & mask_c;
                const int w_b = (r_hi + ep_m) & mask_c;
                if (w_a <= w_b) {
                    g1_beg = w_a >> 7; g1_end = (w_b >> 7) + 1;
                    u1_beg = g1_beg + (((w_a & 127) != 0) ? 1 : 0);
                    u1_end = g1_end - (((w_b & 127) != 127) ? 1 : 0);
                    if (u1_beg > u1_end) u1_beg = u1_end;
                } else {
                    const int gb = w_b >> 7, ga = w_a >> 7;
                    if (gb == ga) {
                        g1_beg = 0; g1_end = gb + 1; u1_beg = 0; u1_end = gb;
                        g2_beg = gb + 1; g2_end = n128; u2_beg = gb + 1; u2_end = n128;
                    } else {
                        g1_beg = 0; g1_end = gb + 1; u1_beg = 0; u1_end = g1_end - (((w_b & 127) != 127) ? 1 : 0);
                        g2_beg = ga; g2_end = n128; u2_beg = ga + (((w_a & 127) != 0) ? 1 : 0); u2_end = n128;
                    }
                }
            }
            bfloat128 mx0 = neg_b, mx1 = neg_b, mx2 = neg_b, mx3 = neg_b;
            #define M15_SW_EDGE(G) do { \
                const int col0 = (G) << 7; \
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + 0, kvh, 0, 0}, scores, SW_L0CS)); \
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + 1, kvh, 0, 0}, scores, SW_L0CS)); \
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + 2, kvh, 0, 0}, scores, SW_L0CS)); \
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + 3, kvh, 0, 0}, scores, SW_L0CS)); \
                const bfloat128 vb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){m15_sw_mask_r(p0.v1, neg_inf, ev_off + col0, q_pos, window, cap, base_p, ep_m, mask_c), m15_sw_mask_r(p0.v2, neg_inf, od_off + col0, q_pos, window, cap, base_p, ep_m, mask_c)}); \
                const bfloat128 vb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){m15_sw_mask_r(p1.v1, neg_inf, ev_off + col0, q_pos, window, cap, base_p, ep_m, mask_c), m15_sw_mask_r(p1.v2, neg_inf, od_off + col0, q_pos, window, cap, base_p, ep_m, mask_c)}); \
                const bfloat128 vb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){m15_sw_mask_r(p2.v1, neg_inf, ev_off + col0, q_pos, window, cap, base_p, ep_m, mask_c), m15_sw_mask_r(p2.v2, neg_inf, od_off + col0, q_pos, window, cap, base_p, ep_m, mask_c)}); \
                const bfloat128 vb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){m15_sw_mask_r(p3.v1, neg_inf, ev_off + col0, q_pos, window, cap, base_p, ep_m, mask_c), m15_sw_mask_r(p3.v2, neg_inf, od_off + col0, q_pos, window, cap, base_p, ep_m, mask_c)}); \
                m15_sw_vlm[0][G] = vb0; m15_sw_vlm[1][G] = vb1; m15_sw_vlm[2][G] = vb2; m15_sw_vlm[3][G] = vb3; \
                mx0 = v_bf16_max_b(mx0, vb0); mx1 = v_bf16_max_b(mx1, vb1); mx2 = v_bf16_max_b(mx2, vb2); mx3 = v_bf16_max_b(mx3, vb3); \
            } while (0)
            #define M15_SW_RUN(UB, UE) do { \
                _Pragma("loop_unroll(1)") \
                for (int g = (UB); g < (UE); ++g) { \
                    const int col0 = g << 7; \
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){col0, m + 0, kvh, 0, 0}, scores, SW_L0CS); \
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){col0, m + 1, kvh, 0, 0}, scores, SW_L0CS); \
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){col0, m + 2, kvh, 0, 0}, scores, SW_L0CS); \
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){col0, m + 3, kvh, 0, 0}, scores, SW_L0CS); \
                    m15_sw_vlm[0][g] = v0; m15_sw_vlm[1][g] = v1; m15_sw_vlm[2][g] = v2; m15_sw_vlm[3][g] = v3; \
                    mx0 = v_bf16_max_b(mx0, v0); mx1 = v_bf16_max_b(mx1, v1); mx2 = v_bf16_max_b(mx2, v2); mx3 = v_bf16_max_b(mx3, v3); \
                } \
            } while (0)
            if (g1_beg < u1_beg) M15_SW_EDGE(g1_beg);
            M15_SW_RUN(u1_beg, u1_end);
            if (u1_end < g1_end) M15_SW_EDGE(u1_end);
            if (g2_beg < g2_end) {
                if (g2_beg < u2_beg) M15_SW_EDGE(g2_beg);
                M15_SW_RUN(u2_beg, u2_end);
                if (u2_end < g2_end) M15_SW_EDGE(u2_end);
            }
            #undef M15_SW_EDGE
            #undef M15_SW_RUN
            if (g1_beg & 1) { m15_sw_vlm[0][g1_beg - 1] = neg_b; m15_sw_vlm[1][g1_beg - 1] = neg_b; m15_sw_vlm[2][g1_beg - 1] = neg_b; m15_sw_vlm[3][g1_beg - 1] = neg_b; }
            if (g2_beg < g2_end) {
                if (g1_end < g2_beg) {
                    if (g1_end & 1) { m15_sw_vlm[0][g1_end] = neg_b; m15_sw_vlm[1][g1_end] = neg_b; m15_sw_vlm[2][g1_end] = neg_b; m15_sw_vlm[3][g1_end] = neg_b; }
                    if (g2_beg & 1) { m15_sw_vlm[0][g2_beg - 1] = neg_b; m15_sw_vlm[1][g2_beg - 1] = neg_b; m15_sw_vlm[2][g2_beg - 1] = neg_b; m15_sw_vlm[3][g2_beg - 1] = neg_b; }
                }
                if (g2_end & 1) { m15_sw_vlm[0][g2_end] = neg_b; m15_sw_vlm[1][g2_end] = neg_b; m15_sw_vlm[2][g2_end] = neg_b; m15_sw_vlm[3][g2_end] = neg_b; }
            } else if (g1_end & 1) {
                m15_sw_vlm[0][g1_end] = neg_b; m15_sw_vlm[1][g1_end] = neg_b; m15_sw_vlm[2][g1_end] = neg_b; m15_sw_vlm[3][g1_end] = neg_b;
            }
            const float64_pair_t mp0 = v_convert_bf16_to_f32_all_b(mx0), mp1 = v_convert_bf16_to_f32_all_b(mx1);
            const float64_pair_t mp2 = v_convert_bf16_to_f32_all_b(mx2), mp3 = v_convert_bf16_to_f32_all_b(mx3);
            float64 mt0 = v_f32_max_b(mp0.v1, mp0.v2), mt1 = v_f32_max_b(mp1.v1, mp1.v2);
            float64 mt2 = v_f32_max_b(mp2.v1, mp2.v2), mt3 = v_f32_max_b(mp3.v1, mp3.v2);
            M15_SW_MAX64_X4(mt0, mt1, mt2, mt3, c4m, c2m, c1m);
            const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt0, mt0});
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt1, mt1});
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt2, mt2});
            const bfloat128 mb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt3, mt3});
            int p1_beg = g1_beg >> 1, p1_end = (g1_end + 1) >> 1;
            int p2_beg = g2_beg >> 1, p2_end = (g2_end + 1) >> 1;
            if (g2_beg < g2_end && g1_end == g2_beg) { p1_end = p2_end; p2_beg = p2_end; }
            bfloat128 b0 = zero_b, b1 = zero_b, b2 = zero_b, b3 = zero_b;
            #define M15_SW_P2Z(PB, PE) do { \
                _Pragma("loop_unroll(1)") \
                for (int pz = (PB); pz < (PE); ++pz) { \
                    const int col = pz << 8; \
                    v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8); \
                    v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8); \
                    v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8); \
                    v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8); \
                } \
            } while (0)
            #define M15_SW_P2R(PB, PE) do { \
                _Pragma("loop_unroll(1)") \
                for (int p = (PB); p < (PE); ++p) { \
                    const int col = p << 8, g0 = p << 1; \
                    const bfloat128 u00 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[0][g0], mb0), kl_b, c119_b), zero_b); \
                    const bfloat128 u01 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[0][g0+1], mb0), kl_b, c119_b), zero_b); \
                    const bfloat128 u10 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[1][g0], mb1), kl_b, c119_b), zero_b); \
                    const bfloat128 u11 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[1][g0+1], mb1), kl_b, c119_b), zero_b); \
                    const bfloat128 u20 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[2][g0], mb2), kl_b, c119_b), zero_b); \
                    const bfloat128 u21 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[2][g0+1], mb2), kl_b, c119_b), zero_b); \
                    const bfloat128 u30 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[3][g0], mb3), kl_b, c119_b), zero_b); \
                    const bfloat128 u31 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sw_vlm[3][g0+1], mb3), kl_b, c119_b), zero_b); \
                    const uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u00, u01}, SW_LINEAR | SW_RHNE); \
                    const uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u10, u11}, SW_LINEAR | SW_RHNE); \
                    const uchar256 pu2 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u20, u21}, SW_LINEAR | SW_RHNE); \
                    const uchar256 pu3 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u30, u31}, SW_LINEAR | SW_RHNE); \
                    const minifloat256 pf0 = *(const minifloat256*)&pu0; \
                    const minifloat256 pf1 = *(const minifloat256*)&pu1; \
                    const minifloat256 pf2 = *(const minifloat256*)&pu2; \
                    const minifloat256 pf3 = *(const minifloat256*)&pu3; \
                    v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, pf0); \
                    v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, pf1); \
                    v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, pf2); \
                    v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, pf3); \
                    const bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0); \
                    const bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1); \
                    const bfloat128_pair_t bp2 = v_convert_f8_to_bf16_all_b(pf2); \
                    const bfloat128_pair_t bp3 = v_convert_f8_to_bf16_all_b(pf3); \
                    b0 += bp0.v1 + bp0.v2; b1 += bp1.v1 + bp1.v2; \
                    b2 += bp2.v1 + bp2.v2; b3 += bp3.v1 + bp3.v2; \
                } \
            } while (0)
            M15_SW_P2Z(0, p1_beg);
            M15_SW_P2R(p1_beg, p1_end);
            if (p2_beg < p2_end) {
                M15_SW_P2Z(p1_end, p2_beg);
                M15_SW_P2R(p2_beg, p2_end);
                M15_SW_P2Z(p2_end, n256);
            } else {
                M15_SW_P2Z(p1_end, n256);
            }
            #undef M15_SW_P2Z
            #undef M15_SW_P2R
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0), f1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2), f3 = v_convert_bf16_to_f32_all_b(b3);
            float64 l0 = f0.v1 + f0.v2, l1 = f1.v1 + f1.v2, l2 = f2.v1 + f2.v2, l3 = f3.v1 + f3.v2;
            M5_SUM64_X4(l0, l1, l2, l3, c4m, c2m, c1m);
            v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l0, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
            v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l1, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
            v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l2, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
            v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, m15_recip_fast64(v_f32_max_b(l3, (float64)1.0e-30f)) * inv_sv, (float64)0.0f));
        }
    }
}
