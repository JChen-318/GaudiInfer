// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Ultra-Fast Direct BF16 -> FP8 E4M3 Online-Softmax Tile Update (H3 bit trick!).
// 5 VPU ops per 256 elements (~6x faster than F32 poly exp2, ~20x faster than ink_exp!).
// Tensors (dim 0 fastest):
//   scores   bf16 [S_tile, Mq, 2]   (from Q_f8 @ K_f8^T, unscaled by qk_scale)
//   pos0_d   i32  [1]
//   m_in     f32  [64, Mq, 2]
//   l_in     f32  [64, Mq, 2]
//   probs_f8 f8   [S_tile, Mq, 2]   (240.0 * exp((s - m_tile) * qk_scale), 0 when masked)
//   m_out    f32  [64, Mq, 2]
//   l_out    f32  [64, Mq, 2]
//   ab_out   f32  [64, Mq, 2]       (lane 0 = alpha_eff, lane 1 = beta_eff * inv_sv; pre-div by l_new on is_last!)
// Scalars: k_base, tile_idx, is_last, window, cap, is_ring, pos0_override, ring_end_override, qk_scale_bits, inv_sv_bits.
// Index space: [Mq, 2].
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_sf8_vlm[4][32];  // 32 KiB VLM (4 rows x S_tile<=4096)

#define M15_MAX64_X4(X0, X1, X2, X3, C4, C2, C1) do { \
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

static inline float64 m15_sf8_mask(float64 val, float64 masked_val, int64 k, int q_pos,
                                   int window, int cap, int is_ring,
                                   int end_p, int base_p, int ep_m, int mask_c) {
    if (is_ring && end_p > cap) {
        k = base_p + ((k - ep_m + cap) & mask_c);
    }
    val = v_f32_mov_vb(val, 0, masked_val, v_i32_cmp_leq_b(k, q_pos), 0);
    if (window > 0) {
        val = v_f32_mov_vb(val, 0, masked_val, v_i32_cmp_less_b(q_pos - k, window), 0);
    }
    return val;
}

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs_f8, tensor m_out, tensor l_out, tensor ab_out,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override, int qk_scale_bits, int inv_sv_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_tile = get_dim_size(scores, 0);
    const int M      = get_dim_size(scores, 1);
    const int T      = M >> 4;
    const int n128   = S_tile >> 7;
    const int n256   = S_tile >> 8;
    const int pos0 = (pos0_override >= 0) ? pos0_override
                   : (s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d)) +
                      (pos0_override == -1 ? 0 : (-pos0_override - 2)));
    const int end_p = ring_end_override >= 0 ? ring_end_override : (pos0 + T);
    const float qk_scale = as_float(qk_scale_bits);
    const float inv_sv   = as_float(inv_sv_bits);
    const float kl_f     = qk_scale * 11.541560327111707f;  // 8 * log2(e) * qk_scale
    const float64_pair_t klp = {(float64)kl_f, (float64)kl_f};
    const bfloat128 kl_b = v_convert_f32_to_bf16_all_b(klp);
    const float64_pair_t c119p = {(float64)118.9057f, (float64)118.9057f};
    const bfloat128 c119_b = v_convert_f32_to_bf16_all_b(c119p);
    const bfloat128 zero_b = (bfloat128)0;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 neg_grd = (float64)(-1.0e20f);
    const float64_pair_t nip = {neg_inf, neg_inf};
    const bfloat128 neg_b = v_convert_f32_to_bf16_all_b(nip);
    const float64 log2e_sc = (float64)(qk_scale * 1.4426950408889634f);

    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 ev_off = lanes << 1;
    const int64 od_off = ev_off + 1;
    const int mask_c = cap - 1;
    const int base_p = end_p - cap;
    const int ep_m = end_p & mask_c;
    const int wrapped = (is_ring && end_p > cap);
    const int single_tile_last = (is_last && tile_idx == 0);
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);

    for (int kvh = start[1]; kvh < end[1]; ++kvh) {
        int m = start[0];
        while (m < end[0]) {
            if (((m & 3) == 0) && (m + 3 < end[0]) && (!wrapped || S_tile == cap)) {
                // 4-row branchless fast path (both !wrapped and wrapped): m..m+3 share token (m>>4) & mask.
                const int q_pos = pos0 + (m >> 4);
                int g1_beg = 0, g1_end = 0, u1_beg = 0, u1_end = 0;
                int g2_beg = n128, g2_end = n128, u2_beg = n128, u2_end = n128;
                int is_empty = 0;
                if (!wrapped) {
                    g1_beg = 0; g1_end = n128;
                    const int valid_hi = q_pos - k_base;
                    if (valid_hi < 0) g1_end = 0;
                    else {
                        const int ge = (valid_hi >> 7) + 1;
                        if (ge < g1_end) g1_end = ge;
                    }
                    if (window > 0 && g1_end > 0) {
                        const int valid_lo = q_pos - window + 1 - k_base;
                        if (valid_lo > 0) {
                            const int gb = valid_lo >> 7;
                            g1_beg = (gb < g1_end) ? gb : g1_end;
                        }
                    }
                    if (g1_beg >= g1_end) {
                        is_empty = 1;
                    } else {
                        u1_beg = g1_beg; u1_end = g1_end;
                        if (window > 0 && (q_pos - (k_base + (g1_beg << 7))) >= window) u1_beg = g1_beg + 1;
                        if ((k_base + ((g1_end - 1) << 7) + 127) > q_pos) u1_end = g1_end - 1;
                        if (u1_beg > u1_end) u1_beg = u1_end;
                    }
                } else {
                    const int r_lo = (window > 0 && (q_pos - window + 1) > base_p) ? (q_pos - window + 1 - base_p) : 0;
                    const int r_hi = ((q_pos - base_p) < cap) ? (q_pos - base_p) : (cap - 1);
                    if (r_hi < r_lo) {
                        is_empty = 1;
                    } else if ((r_hi - r_lo + 1) >= cap) {
                        g1_beg = 0; g1_end = n128; u1_beg = 0; u1_end = n128;
                    } else {
                        const int w_a = (r_lo + ep_m) & mask_c;
                        const int w_b = (r_hi + ep_m) & mask_c;
                        if (w_a <= w_b) {
                            g1_beg = w_a >> 7;
                            g1_end = (w_b >> 7) + 1;
                            u1_beg = g1_beg + (((w_a & 127) != 0) ? 1 : 0);
                            u1_end = g1_end - (((w_b & 127) != 127) ? 1 : 0);
                            if (u1_beg > u1_end) u1_beg = u1_end;
                        } else {
                            const int gb = w_b >> 7;
                            const int ga = w_a >> 7;
                            if (gb == ga) {
                                g1_beg = 0; g1_end = gb + 1; u1_beg = 0; u1_end = gb;
                                g2_beg = gb + 1; g2_end = n128; u2_beg = gb + 1; u2_end = n128;
                            } else {
                                g1_beg = 0; g1_end = gb + 1;
                                u1_beg = 0; u1_end = g1_end - (((w_b & 127) != 127) ? 1 : 0);
                                g2_beg = ga; g2_end = n128;
                                u2_beg = ga + (((w_a & 127) != 0) ? 1 : 0); u2_end = n128;
                            }
                        }
                    }
                }
                if (is_empty) {
                    #pragma loop_unroll(1)
                    for (int p = 0; p < n256; ++p) {
                        const int col = p << 8;
                        v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8);
                        v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8);
                        v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8);
                        v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8);
                    }
                    #pragma loop_unroll(4)
                    for (int r = 0; r < 4; ++r) {
                        int5 mlc = {0, m + r, kvh, 0, 0};
                        float64 m_old = neg_inf, l_old = (float64)0.0f;
                        if (tile_idx > 0) {
                            m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                            l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
                        }
                        float64 m_new = is_last ? v_f32_sel_less_f32_b(m_old, neg_grd, (float64)0.0f, m_old) : m_old;
                        float64 alp = (tile_idx > 0) ? (float64)1.0f : (float64)0.0f;
                        if (is_last) alp = single_tile_last ? (float64)0.0f : (alp * m15_recip_fast64(v_f32_max_b(l_old, (float64)1.0e-30f)));
                        v_f32_st_tnsr(mlc, m_out, m_new);
                        v_f32_st_tnsr(mlc, l_out, l_old);
                        v_f32_st_tnsr(mlc, ab_out, v_f32_sel_eq_i32_b(lanes, 1, (float64)0.0f, alp));
                    }
                    m += 4;
                    continue;
                }
                bfloat128 mx0 = neg_b, mx1 = neg_b, mx2 = neg_b, mx3 = neg_b;
                #define M15_SF8_PASS1_EDGE(GBEG, GEND, IS_RING) do { \
                    for (int g = (GBEG); g < (GEND); ++g) { \
                        const int col0 = g << 7; \
                        const int pa = k_base + col0; \
                        _Pragma("loop_unroll(4)") \
                        for (int r = 0; r < 4; ++r) { \
                            float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m + r, kvh, 0, 0}, scores, SW_L0CS)); \
                            v.v1 = m15_sf8_mask(v.v1, neg_inf, ev_off + pa, q_pos, window, cap, (IS_RING), end_p, base_p, ep_m, mask_c); \
                            v.v2 = m15_sf8_mask(v.v2, neg_inf, od_off + pa, q_pos, window, cap, (IS_RING), end_p, base_p, ep_m, mask_c); \
                            const bfloat128 vb = v_convert_f32_to_bf16_all_b(v); \
                            m15_sf8_vlm[r][g] = vb; \
                            if (r == 0) mx0 = v_bf16_max_b(mx0, vb); \
                            else if (r == 1) mx1 = v_bf16_max_b(mx1, vb); \
                            else if (r == 2) mx2 = v_bf16_max_b(mx2, vb); \
                            else mx3 = v_bf16_max_b(mx3, vb); \
                        } \
                    } \
                } while (0)
                #define M15_SF8_PASS1_RUN(UBEG, UEND) do { \
                    _Pragma("loop_unroll(1)") \
                    for (int g = (UBEG); g < (UEND); ++g) { \
                        const int col0 = g << 7; \
                        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){col0, m + 0, kvh, 0, 0}, scores, SW_L0CS); \
                        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){col0, m + 1, kvh, 0, 0}, scores, SW_L0CS); \
                        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){col0, m + 2, kvh, 0, 0}, scores, SW_L0CS); \
                        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){col0, m + 3, kvh, 0, 0}, scores, SW_L0CS); \
                        m15_sf8_vlm[0][g] = v0; m15_sf8_vlm[1][g] = v1; \
                        m15_sf8_vlm[2][g] = v2; m15_sf8_vlm[3][g] = v3; \
                        mx0 = v_bf16_max_b(mx0, v0); mx1 = v_bf16_max_b(mx1, v1); \
                        mx2 = v_bf16_max_b(mx2, v2); mx3 = v_bf16_max_b(mx3, v3); \
                    } \
                } while (0)
                if (!wrapped) {
                    M15_SF8_PASS1_EDGE(g1_beg, u1_beg, 0);
                    M15_SF8_PASS1_RUN(u1_beg, u1_end);
                    M15_SF8_PASS1_EDGE(u1_end, g1_end, 0);
                } else {
                    M15_SF8_PASS1_EDGE(g1_beg, u1_beg, 1);
                    M15_SF8_PASS1_RUN(u1_beg, u1_end);
                    M15_SF8_PASS1_EDGE(u1_end, g1_end, 1);
                    if (g2_beg < g2_end) {
                        M15_SF8_PASS1_EDGE(g2_beg, u2_beg, 1);
                        M15_SF8_PASS1_RUN(u2_beg, u2_end);
                        M15_SF8_PASS1_EDGE(u2_end, g2_end, 1);
                    }
                }
                #undef M15_SF8_PASS1_EDGE
                #undef M15_SF8_PASS1_RUN
                // Pad odd pair boundaries with neg_b so Pass 2 is 100% branchless!
                if (g1_beg & 1) {
                    m15_sf8_vlm[0][g1_beg - 1] = neg_b; m15_sf8_vlm[1][g1_beg - 1] = neg_b;
                    m15_sf8_vlm[2][g1_beg - 1] = neg_b; m15_sf8_vlm[3][g1_beg - 1] = neg_b;
                }
                if (g2_beg < g2_end) {
                    if (g1_end < g2_beg) {
                        if (g1_end & 1) {
                            m15_sf8_vlm[0][g1_end] = neg_b; m15_sf8_vlm[1][g1_end] = neg_b;
                            m15_sf8_vlm[2][g1_end] = neg_b; m15_sf8_vlm[3][g1_end] = neg_b;
                        }
                        if (g2_beg & 1) {
                            m15_sf8_vlm[0][g2_beg - 1] = neg_b; m15_sf8_vlm[1][g2_beg - 1] = neg_b;
                            m15_sf8_vlm[2][g2_beg - 1] = neg_b; m15_sf8_vlm[3][g2_beg - 1] = neg_b;
                        }
                    }
                    if (g2_end & 1) {
                        m15_sf8_vlm[0][g2_end] = neg_b; m15_sf8_vlm[1][g2_end] = neg_b;
                        m15_sf8_vlm[2][g2_end] = neg_b; m15_sf8_vlm[3][g2_end] = neg_b;
                    }
                } else {
                    if (g1_end & 1) {
                        m15_sf8_vlm[0][g1_end] = neg_b; m15_sf8_vlm[1][g1_end] = neg_b;
                        m15_sf8_vlm[2][g1_end] = neg_b; m15_sf8_vlm[3][g1_end] = neg_b;
                    }
                }
                const float64_pair_t mp0 = v_convert_bf16_to_f32_all_b(mx0);
                const float64_pair_t mp1 = v_convert_bf16_to_f32_all_b(mx1);
                const float64_pair_t mp2 = v_convert_bf16_to_f32_all_b(mx2);
                const float64_pair_t mp3 = v_convert_bf16_to_f32_all_b(mx3);
                float64 mt0 = v_f32_max_b(mp0.v1, mp0.v2), mt1 = v_f32_max_b(mp1.v1, mp1.v2);
                float64 mt2 = v_f32_max_b(mp2.v1, mp2.v2), mt3 = v_f32_max_b(mp3.v1, mp3.v2);
                M15_MAX64_X4(mt0, mt1, mt2, mt3, c4m, c2m, c1m);
                const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt0, mt0});
                const bfloat128 mb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt1, mt1});
                const bfloat128 mb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt2, mt2});
                const bfloat128 mb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){mt3, mt3});
                int p1_beg = g1_beg >> 1;
                int p1_end = (g1_end + 1) >> 1;
                int p2_beg = g2_beg >> 1;
                int p2_end = (g2_end + 1) >> 1;
                if (g2_beg < g2_end && g1_end == g2_beg) {
                    p1_end = p2_end;
                    p2_beg = p2_end;
                }
                bfloat128 b0 = zero_b, b1 = zero_b, b2 = zero_b, b3 = zero_b;
                #define M15_SF8_PASS2_ZERO(PB, PE) do { \
                    _Pragma("loop_unroll(1)") \
                    for (int pz = (PB); pz < (PE); ++pz) { \
                        const int col = pz << 8; \
                        v_f8_st_tnsr((int5){col, m + 0, kvh, 0, 0}, probs_f8, zero_f8); \
                        v_f8_st_tnsr((int5){col, m + 1, kvh, 0, 0}, probs_f8, zero_f8); \
                        v_f8_st_tnsr((int5){col, m + 2, kvh, 0, 0}, probs_f8, zero_f8); \
                        v_f8_st_tnsr((int5){col, m + 3, kvh, 0, 0}, probs_f8, zero_f8); \
                    } \
                } while (0)
                #define M15_SF8_PASS2_RUN(PB, PE) do { \
                    _Pragma("loop_unroll(1)") \
                    for (int p = (PB); p < (PE); ++p) { \
                        const int col = p << 8; \
                        const int g0 = p << 1; \
                        const bfloat128 u00 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[0][g0], mb0), kl_b, c119_b), zero_b); \
                        const bfloat128 u01 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[0][g0+1], mb0), kl_b, c119_b), zero_b); \
                        const bfloat128 u10 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[1][g0], mb1), kl_b, c119_b), zero_b); \
                        const bfloat128 u11 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[1][g0+1], mb1), kl_b, c119_b), zero_b); \
                        const bfloat128 u20 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[2][g0], mb2), kl_b, c119_b), zero_b); \
                        const bfloat128 u21 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[2][g0+1], mb2), kl_b, c119_b), zero_b); \
                        const bfloat128 u30 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[3][g0], mb3), kl_b, c119_b), zero_b); \
                        const bfloat128 u31 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(m15_sf8_vlm[3][g0+1], mb3), kl_b, c119_b), zero_b); \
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
                M15_SF8_PASS2_ZERO(0, p1_beg);
                M15_SF8_PASS2_RUN(p1_beg, p1_end);
                if (p2_beg < p2_end) {
                    M15_SF8_PASS2_ZERO(p1_end, p2_beg);
                    M15_SF8_PASS2_RUN(p2_beg, p2_end);
                    M15_SF8_PASS2_ZERO(p2_end, n256);
                } else {
                    M15_SF8_PASS2_ZERO(p1_end, n256);
                }
                #undef M15_SF8_PASS2_ZERO
                #undef M15_SF8_PASS2_RUN
                // Zero-stall 4-row horizontal sum!
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
                float64 l0 = f0.v1 + f0.v2, l1 = f1.v1 + f1.v2, l2 = f2.v1 + f2.v2, l3 = f3.v1 + f3.v2;
                M5_SUM64_X4(l0, l1, l2, l3, c4m, c2m, c1m);
                if (single_tile_last) {
                    const float64 be0 = m15_recip_fast64(v_f32_max_b(l0, (float64)1.0e-30f)) * inv_sv;
                    const float64 be1 = m15_recip_fast64(v_f32_max_b(l1, (float64)1.0e-30f)) * inv_sv;
                    const float64 be2 = m15_recip_fast64(v_f32_max_b(l2, (float64)1.0e-30f)) * inv_sv;
                    const float64 be3 = m15_recip_fast64(v_f32_max_b(l3, (float64)1.0e-30f)) * inv_sv;
                    v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be0, (float64)0.0f));
                    v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be1, (float64)0.0f));
                    v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be2, (float64)0.0f));
                    v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be3, (float64)0.0f));
                } else {
                    const float64 mts[4] = {mt0, mt1, mt2, mt3};
                    const float64 lts[4] = {l0, l1, l2, l3};
                    #pragma loop_unroll(4)
                    for (int r = 0; r < 4; ++r) {
                        int5 mlc = {0, m + r, kvh, 0, 0};
                        float64 m_old = neg_inf, l_old = (float64)0.0f;
                        if (tile_idx > 0) {
                            m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                            l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
                        }
                        float64 m_new = v_f32_max_b(mts[r], m_old);
                        if (is_last) m_new = v_f32_sel_less_f32_b(m_new, neg_grd, (float64)0.0f, m_new);
                        float64 alp = (tile_idx > 0) ? v_f32_sel_grt_f32_b(m_old, neg_grd, m15_exp2_le0_64((m_old - m_new) * log2e_sc), (float64)0.0f) : (float64)0.0f;
                        const float64 bet = v_f32_sel_grt_f32_b(mts[r], neg_grd, m15_exp2_le0_64((mts[r] - m_new) * log2e_sc), (float64)0.0f);
                        const float64 l_new = v_f32_mac_b(l_old, alp, bet * lts[r]);
                        float64 a_eff = alp, b_eff = bet * inv_sv;
                        if (is_last) {
                            const float64 inv_l = m15_recip_fast64(v_f32_max_b(l_new, (float64)1.0e-30f));
                            a_eff = alp * inv_l;
                            b_eff = (bet * inv_sv) * inv_l;
                        }
                        v_f32_st_tnsr(mlc, m_out, m_new);
                        v_f32_st_tnsr(mlc, l_out, l_new);
                        v_f32_st_tnsr(mlc, ab_out, v_f32_sel_eq_i32_b(lanes, 1, b_eff, a_eff));
                    }
                }
                m += 4;
                continue;
            }
            const int q_pos = pos0 + (m >> 4);
            int g_beg = 0, g_end = n128;
            if (!wrapped) {
                const int valid_hi = q_pos - k_base;
                if (valid_hi < 0) g_end = 0;
                else {
                    const int ge = (valid_hi >> 7) + 1;
                    if (ge < g_end) g_end = ge;
                }
                if (window > 0 && g_end > 0) {
                    const int valid_lo = q_pos - window + 1 - k_base;
                    if (valid_lo > 0) {
                        const int gb = valid_lo >> 7;
                        g_beg = (gb < g_end) ? gb : g_end;
                    }
                }
            }

            bfloat128 mx0 = neg_b, mx1 = neg_b, mx2 = neg_b, mx3 = neg_b;
            unsigned active_mask = 0u;
            if (!wrapped) {
                int u_beg = g_beg, u_end = g_end;
                if (g_beg < g_end) {
                    if (window > 0 && (q_pos - (k_base + (g_beg << 7))) >= window) u_beg = g_beg + 1;
                    if ((k_base + ((g_end - 1) << 7) + 127) > q_pos) u_end = g_end - 1;
                    if (u_beg > u_end) u_beg = u_end;
                    for (int g = g_beg; g < u_beg; ++g) {
                        const int col0 = g << 7;
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores));
                        v.v1 = m15_sf8_mask(v.v1, neg_inf, ev_off + k_base + col0, q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_sf8_mask(v.v2, neg_inf, od_off + k_base + col0, q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        const bfloat128 vb = v_convert_f32_to_bf16_all_b(v);
                        m15_sf8_vlm[0][g] = vb;
                        mx0 = v_bf16_max_b(mx0, vb);
                        active_mask |= (1u << g);
                    }
                    int g = u_beg;
                    for (; g + 3 < u_end; g += 4) {
                        const int col0 = g << 7;
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col0 + 128, m, kvh, 0, 0}, scores);
                        const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){col0 + 256, m, kvh, 0, 0}, scores);
                        const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){col0 + 384, m, kvh, 0, 0}, scores);
                        m15_sf8_vlm[0][g + 0] = x0; m15_sf8_vlm[0][g + 1] = x1;
                        m15_sf8_vlm[0][g + 2] = x2; m15_sf8_vlm[0][g + 3] = x3;
                        mx0 = v_bf16_max_b(mx0, x0); mx1 = v_bf16_max_b(mx1, x1);
                        mx2 = v_bf16_max_b(mx2, x2); mx3 = v_bf16_max_b(mx3, x3);
                        active_mask |= (0xfu << g);
                    }
                    for (; g < u_end; ++g) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){g << 7, m, kvh, 0, 0}, scores);
                        m15_sf8_vlm[0][g] = x0;
                        mx0 = v_bf16_max_b(mx0, x0);
                        active_mask |= (1u << g);
                    }
                    for (int g2 = u_end; g2 < g_end; ++g2) {
                        const int col0 = g2 << 7;
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores));
                        v.v1 = m15_sf8_mask(v.v1, neg_inf, ev_off + k_base + col0, q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_sf8_mask(v.v2, neg_inf, od_off + k_base + col0, q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        const bfloat128 vb = v_convert_f32_to_bf16_all_b(v);
                        m15_sf8_vlm[0][g2] = vb;
                        mx0 = v_bf16_max_b(mx0, vb);
                        active_mask |= (1u << g2);
                    }
                    // Pad odd pair boundaries with neg_b so Pass 2 runs 100% branchless!
                    if (g_beg & 1) m15_sf8_vlm[0][g_beg - 1] = neg_b;
                    if (g_end & 1) m15_sf8_vlm[0][g_end] = neg_b;
                }
            } else {
                for (int g = g_beg; g < g_end; ++g) {
                    const int col0 = g << 7;
                    const int p_a = k_base + col0;
                    const int p_b = p_a + 127;
                    int all_valid = 0;
                    if (p_b < ep_m || p_a >= ep_m) {
                        const int ka = base_p + ((p_a - ep_m + cap) & mask_c);
                        const int kb = ka + 127;
                        if (ka > q_pos || (window > 0 && (q_pos - kb) >= window)) {
                            m15_sf8_vlm[0][g] = neg_b;
                            continue;
                        }
                        if (kb <= q_pos && (window == 0 || (q_pos - ka) < window)) all_valid = 1;
                    }
                    active_mask |= (1u << g);
                    bfloat128 vb = v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores);
                    if (!all_valid) {
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(vb);
                        v.v1 = m15_sf8_mask(v.v1, neg_inf, ev_off + p_a, q_pos, window, cap, 1, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_sf8_mask(v.v2, neg_inf, od_off + p_a, q_pos, window, cap, 1, end_p, base_p, ep_m, mask_c);
                        vb = v_convert_f32_to_bf16_all_b(v);
                    }
                    m15_sf8_vlm[0][g] = vb;
                    mx0 = v_bf16_max_b(mx0, vb);
                }
            }

            const bfloat128 mm = v_bf16_max_b(v_bf16_max_b(mx0, mx1), v_bf16_max_b(mx2, mx3));
            const float64_pair_t mfp = v_convert_bf16_to_f32_all_b(mm);
            const float64 m_tile = m5_r_max64(v_f32_max_b(mfp.v1, mfp.v2));
            const float64_pair_t mtp = {m_tile, m_tile};
            const bfloat128 mt_b = v_convert_f32_to_bf16_all_b(mtp);

            // Pass 2: Branchless 4-pair-unrolled 5-op direct BF16 -> FP8 E4M3 probabilities + sum!
            bfloat128 bacc0 = zero_b, bacc1 = zero_b, bacc2 = zero_b, bacc3 = zero_b;
            if (active_mask != 0u) {
                const int p_beg = g_beg >> 1;
                const int p_end = (g_end + 1) >> 1;
                int p = p_beg;
                #pragma loop_unroll(1)
                for (; p + 3 < p_end; p += 4) {
                    const int g0 = p << 1;
                    const bfloat128 x0 = m15_sf8_vlm[0][g0 + 0], x1 = m15_sf8_vlm[0][g0 + 1];
                    const bfloat128 x2 = m15_sf8_vlm[0][g0 + 2], x3 = m15_sf8_vlm[0][g0 + 3];
                    const bfloat128 x4 = m15_sf8_vlm[0][g0 + 4], x5 = m15_sf8_vlm[0][g0 + 5];
                    const bfloat128 x6 = m15_sf8_vlm[0][g0 + 6], x7 = m15_sf8_vlm[0][g0 + 7];
                    const bfloat128 u0 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x0, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u1 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x1, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u2 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x2, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u3 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x3, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u4 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x4, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u5 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x5, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u6 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x6, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u7 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x7, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128_pair_t up0 = {u0, u1}, up1 = {u2, u3}, up2 = {u4, u5}, up3 = {u6, u7};
                    const uchar256 pu0 = v_convert_bf16_to_u8_all_b(up0, SW_LINEAR | SW_RHNE);
                    const uchar256 pu1 = v_convert_bf16_to_u8_all_b(up1, SW_LINEAR | SW_RHNE);
                    const uchar256 pu2 = v_convert_bf16_to_u8_all_b(up2, SW_LINEAR | SW_RHNE);
                    const uchar256 pu3 = v_convert_bf16_to_u8_all_b(up3, SW_LINEAR | SW_RHNE);
                    const minifloat256 pf0 = *(const minifloat256*)&pu0;
                    const minifloat256 pf1 = *(const minifloat256*)&pu1;
                    const minifloat256 pf2 = *(const minifloat256*)&pu2;
                    const minifloat256 pf3 = *(const minifloat256*)&pu3;
                    v_f8_st_tnsr((int5){(p + 0) << 8, m, kvh, 0, 0}, probs_f8, pf0);
                    v_f8_st_tnsr((int5){(p + 1) << 8, m, kvh, 0, 0}, probs_f8, pf1);
                    v_f8_st_tnsr((int5){(p + 2) << 8, m, kvh, 0, 0}, probs_f8, pf2);
                    v_f8_st_tnsr((int5){(p + 3) << 8, m, kvh, 0, 0}, probs_f8, pf3);
                    const bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0);
                    const bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1);
                    const bfloat128_pair_t bp2 = v_convert_f8_to_bf16_all_b(pf2);
                    const bfloat128_pair_t bp3 = v_convert_f8_to_bf16_all_b(pf3);
                    bacc0 += bp0.v1 + bp0.v2;
                    bacc1 += bp1.v1 + bp1.v2;
                    bacc2 += bp2.v1 + bp2.v2;
                    bacc3 += bp3.v1 + bp3.v2;
                }
                for (; p < p_end; ++p) {
                    const int g0 = p << 1;
                    const bfloat128 x0 = m15_sf8_vlm[0][g0 + 0], x1 = m15_sf8_vlm[0][g0 + 1];
                    const bfloat128 u0 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x0, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128 u1 = v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x1, mt_b), kl_b, c119_b), zero_b);
                    const bfloat128_pair_t up = {u0, u1};
                    const uchar256 pu = v_convert_bf16_to_u8_all_b(up, SW_LINEAR | SW_RHNE);
                    const minifloat256 pf = *(const minifloat256*)&pu;
                    v_f8_st_tnsr((int5){p << 8, m, kvh, 0, 0}, probs_f8, pf);
                    const bfloat128_pair_t bp = v_convert_f8_to_bf16_all_b(pf);
                    bacc0 += bp.v1;
                    bacc1 += bp.v2;
                }
                for (int pz = 0; pz < p_beg; ++pz) v_f8_st_tnsr((int5){pz << 8, m, kvh, 0, 0}, probs_f8, zero_f8);
                for (int pz = p_end; pz < n256; ++pz) v_f8_st_tnsr((int5){pz << 8, m, kvh, 0, 0}, probs_f8, zero_f8);
            } else {
                for (int pz = 0; pz < n256; ++pz) v_f8_st_tnsr((int5){pz << 8, m, kvh, 0, 0}, probs_f8, zero_f8);
            }
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(bacc0 + bacc1);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(bacc2 + bacc3);
            const float64 l_tile = m5_r_sum64((f0.v1 + f0.v2) + (f1.v1 + f1.v2));
            int5 mlc = {0, m, kvh, 0, 0};
            float64 m_old = neg_inf, l_old = (float64)0.0f;
            if (tile_idx > 0) {
                m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
            }
            float64 m_new = v_f32_max_b(m_tile, m_old);
            if (is_last) m_new = v_f32_sel_less_f32_b(m_new, neg_grd, (float64)0.0f, m_new);
            float64 alp = (float64)0.0f;
            if (tile_idx > 0) {
                alp = v_f32_sel_grt_f32_b(m_old, neg_grd, m15_exp2_le0_64((m_old - m_new) * log2e_sc), (float64)0.0f);
            }
            const float64 bet = v_f32_sel_grt_f32_b(m_tile, neg_grd, m15_exp2_le0_64((m_tile - m_new) * log2e_sc), (float64)0.0f);
            const float64 l_new = v_f32_mac_b(l_old, alp, bet * l_tile);
            float64 a_eff = alp, b_eff = bet * inv_sv;
            if (is_last) {
                const float64 inv_l = m15_recip_fast64(v_f32_max_b(l_new, (float64)1.0e-30f));
                a_eff = single_tile_last ? (float64)0.0f : (alp * inv_l);
                b_eff = (bet * inv_sv) * inv_l;
            }
            const float64 ab = v_f32_sel_eq_i32_b(lanes, 1, b_eff, a_eff);
            v_f32_st_tnsr(mlc, m_out, m_new);
            v_f32_st_tnsr(mlc, l_out, l_new);
            v_f32_st_tnsr(mlc, ab_out, ab);
            ++m;
        }
    }
}
