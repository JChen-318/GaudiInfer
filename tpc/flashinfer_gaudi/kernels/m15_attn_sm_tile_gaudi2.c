// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Online-Softmax Tile Update for GQA 16:1 Attention (B=2 KV heads, M=16*T, N=S_tile <= 4096).
// Optimized: bfloat128 VLM (8 KiB for S_tile=4096!) + 4-way unroll + branchless deg-4 exp2_le0_64 (0 sel_grt!)
//   + mask-free interior fast path + active_mask=0 exp skip!
#include "m15_math_gaudi2.h"

static inline float64 m15_apply_mask(float64 val, float64 masked_val, int64 k, int q_pos,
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

__local__ bfloat128 m15_sm_b[32];  // 8 KiB VLM (supports S_tile up to 4096 -> 32 x 128!)

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs, tensor m_out, tensor l_out, tensor alpha,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S_tile = get_dim_size(scores, 0);
    const int M = get_dim_size(scores, 1);
    const int T = M >> 4;
    const int n128 = S_tile >> 7;  // <= 32
    const int pos0 = (pos0_override >= 0) ? pos0_override
                   : (s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d)) +
                      (pos0_override == -1 ? 0 : (-pos0_override - 2)));
    const int end_p = ring_end_override >= 0 ? ring_end_override : (pos0 + T);
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 ev_off = lanes << 1;
    const int64 od_off = ev_off + 1;
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 neg_grd = (float64)(-1.0e20f);
    const float64_pair_t ni_p = {neg_inf, neg_inf};
    const bfloat128 neg_bf16 = v_convert_f32_to_bf16_all_b(ni_p);
    const float64 log2e = (float64)1.4426950408889634f;
    const bfloat128 zb = (bfloat128)0;
    const int mask_c = cap - 1;
    const int base_p = end_p - cap;
    const int ep_m = end_p & mask_c;
    const int wrapped = (is_ring && end_p > cap);
    const int single_tile_last = (is_last && tile_idx == 0);

    for (int kvh = start[1]; kvh < end[1]; ++kvh) {
        for (int m = start[0]; m < end[0]; ++m) {
            const int q_pos = pos0 + (m >> 4);

            int g_beg = 0;
            int g_end = n128;
            if (!wrapped) {
                const int valid_hi = q_pos - k_base;
                if (valid_hi < 0) {
                    g_end = 0;
                } else {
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

            unsigned active_mask = 0u;
            bfloat128 bmax0 = neg_bf16, bmax1 = neg_bf16, bmax2 = neg_bf16, bmax3 = neg_bf16;

            if (!wrapped) {
                // Fast unmasked interior range [u_beg, u_end)
                int u_beg = g_beg;
                int u_end = g_end;
                if (g_beg < g_end) {
                    const int c0_lo = k_base + (g_beg << 7);
                    if (window > 0 && (q_pos - c0_lo) >= window) u_beg = g_beg + 1;
                    const int c1_hi = k_base + ((g_end - 1) << 7) + 127;
                    if (c1_hi > q_pos) u_end = g_end - 1;
                    if (u_beg > u_end) u_beg = u_end;
                    // Masked head vector(s) before u_beg
                    for (int g = g_beg; g < u_beg; ++g) {
                        const int col0 = g << 7;
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores, SW_L0CS));
                        v.v1 = m15_apply_mask(v.v1, neg_inf, ev_off + (k_base + col0), q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_apply_mask(v.v2, neg_inf, od_off + (k_base + col0), q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        const bfloat128 vb = v_convert_f32_to_bf16_all_b(v);
                        m15_sm_b[g] = vb;
                        bmax0 = v_bf16_max_b(bmax0, vb);
                        active_mask |= (1u << g);
                    }
                    // 4-way unrolled pure-BF16 interior max!
                    int g = u_beg;
                    for (; g + 3 < u_end; g += 4) {
                        const int col0 = g << 7;
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores, SW_L0CS);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){col0 + 128, m, kvh, 0, 0}, scores, SW_L0CS);
                        const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){col0 + 256, m, kvh, 0, 0}, scores, SW_L0CS);
                        const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){col0 + 384, m, kvh, 0, 0}, scores, SW_L0CS);
                        m15_sm_b[g + 0] = x0; m15_sm_b[g + 1] = x1;
                        m15_sm_b[g + 2] = x2; m15_sm_b[g + 3] = x3;
                        bmax0 = v_bf16_max_b(bmax0, x0);
                        bmax1 = v_bf16_max_b(bmax1, x1);
                        bmax2 = v_bf16_max_b(bmax2, x2);
                        bmax3 = v_bf16_max_b(bmax3, x3);
                        active_mask |= (0xfu << g);
                    }
                    for (; g < u_end; ++g) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){g << 7, m, kvh, 0, 0}, scores, SW_L0CS);
                        m15_sm_b[g] = x0;
                        bmax0 = v_bf16_max_b(bmax0, x0);
                        active_mask |= (1u << g);
                    }
                    // Masked tail vector(s) at [u_end, g_end)
                    for (int g = u_end; g < g_end; ++g) {
                        const int col0 = g << 7;
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores, SW_L0CS));
                        v.v1 = m15_apply_mask(v.v1, neg_inf, ev_off + (k_base + col0), q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_apply_mask(v.v2, neg_inf, od_off + (k_base + col0), q_pos, window, cap, 0, end_p, base_p, ep_m, mask_c);
                        const bfloat128 vb = v_convert_f32_to_bf16_all_b(v);
                        m15_sm_b[g] = vb;
                        bmax0 = v_bf16_max_b(bmax0, vb);
                        active_mask |= (1u << g);
                    }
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
                        if (ka > q_pos || (window > 0 && (q_pos - kb) >= window)) continue;
                        if (kb <= q_pos && (window == 0 || (q_pos - ka) < window)) all_valid = 1;
                    }
                    active_mask |= (1u << g);
                    bfloat128 vb = v_bf16_ld_tnsr_b((int5){col0, m, kvh, 0, 0}, scores, SW_L0CS);
                    if (!all_valid) {
                        float64_pair_t v = v_convert_bf16_to_f32_all_b(vb);
                        v.v1 = m15_apply_mask(v.v1, neg_inf, ev_off + p_a, q_pos, window, cap, 1, end_p, base_p, ep_m, mask_c);
                        v.v2 = m15_apply_mask(v.v2, neg_inf, od_off + p_a, q_pos, window, cap, 1, end_p, base_p, ep_m, mask_c);
                        vb = v_convert_f32_to_bf16_all_b(v);
                    }
                    m15_sm_b[g] = vb;
                    bmax0 = v_bf16_max_b(bmax0, vb);
                }
            }

            const bfloat128 mm = v_bf16_max_b(v_bf16_max_b(bmax0, bmax1), v_bf16_max_b(bmax2, bmax3));
            const float64_pair_t mfp = v_convert_bf16_to_f32_all_b(mm);
            const float64 tmax = m5_r_max64(v_f32_max_b(mfp.v1, mfp.v2));

            int5 mlc = {0, m, kvh, 0, 0};
            float64 m_old = neg_inf;
            float64 l_old = (float64)0.0f;
            if (tile_idx > 0) {
                m_old = v_f32_ld_tnsr_b(mlc, m_in, SW_L0CS);
                l_old = v_f32_ld_tnsr_b(mlc, l_in, SW_L0CS);
            }
            float64 m_new = v_f32_max_b(tmax, m_old);
            if (is_last) {
                m_new = v_f32_sel_less_f32_b(m_new, neg_grd, (float64)0.0f, m_new);
            }
            float64 alp = (float64)0.0f;
            if (tile_idx > 0) {
                alp = v_f32_sel_grt_f32_b(m_old, neg_grd, m15_exp2_le0_64((m_old - m_new) * log2e), (float64)0.0f);
            }

            float64 l_tile = (float64)0.0f;
            if (active_mask != 0u) {
                const float64 neg_m_log2e = -(m_new * log2e);
                float64 psum0 = (float64)0.0f, psum1 = (float64)0.0f;
                const int all_active = (!wrapped && g_end > g_beg);
                if (all_active) {
                    int g = g_beg;
                    for (; g + 3 < g_end; g += 4) {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m15_sm_b[g + 0]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(m15_sm_b[g + 1]);
                        const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(m15_sm_b[g + 2]);
                        const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(m15_sm_b[g + 3]);
                        const float64 e0v = m15_exp2_le0_64(v_f32_mac_b(f0.v1, log2e, neg_m_log2e));
                        const float64 e0o = m15_exp2_le0_64(v_f32_mac_b(f0.v2, log2e, neg_m_log2e));
                        const float64 e1v = m15_exp2_le0_64(v_f32_mac_b(f1.v1, log2e, neg_m_log2e));
                        const float64 e1o = m15_exp2_le0_64(v_f32_mac_b(f1.v2, log2e, neg_m_log2e));
                        const float64 e2v = m15_exp2_le0_64(v_f32_mac_b(f2.v1, log2e, neg_m_log2e));
                        const float64 e2o = m15_exp2_le0_64(v_f32_mac_b(f2.v2, log2e, neg_m_log2e));
                        const float64 e3v = m15_exp2_le0_64(v_f32_mac_b(f3.v1, log2e, neg_m_log2e));
                        const float64 e3o = m15_exp2_le0_64(v_f32_mac_b(f3.v2, log2e, neg_m_log2e));
                        psum0 += (e0v + e0o) + (e1v + e1o);
                        psum1 += (e2v + e2o) + (e3v + e3o);
                        const float64_pair_t p0 = {e0v, e0o}, p1 = {e1v, e1o}, p2 = {e2v, e2o}, p3 = {e3v, e3o};
                        const bfloat128 b0 = v_convert_f32_to_bf16_all_b(p0);
                        const bfloat128 b1 = v_convert_f32_to_bf16_all_b(p1);
                        const bfloat128 b2 = v_convert_f32_to_bf16_all_b(p2);
                        const bfloat128 b3 = v_convert_f32_to_bf16_all_b(p3);
                        if (single_tile_last) {
                            m15_sm_b[g + 0] = b0; m15_sm_b[g + 1] = b1;
                            m15_sm_b[g + 2] = b2; m15_sm_b[g + 3] = b3;
                        } else {
                            v_bf16_st_tnsr((int5){(g + 0) << 7, m, kvh, 0, 0}, probs, b0);
                            v_bf16_st_tnsr((int5){(g + 1) << 7, m, kvh, 0, 0}, probs, b1);
                            v_bf16_st_tnsr((int5){(g + 2) << 7, m, kvh, 0, 0}, probs, b2);
                            v_bf16_st_tnsr((int5){(g + 3) << 7, m, kvh, 0, 0}, probs, b3);
                        }
                    }
                    for (; g < g_end; ++g) {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m15_sm_b[g]);
                        const float64 pe = m15_exp2_le0_64(v_f32_mac_b(f0.v1, log2e, neg_m_log2e));
                        const float64 po = m15_exp2_le0_64(v_f32_mac_b(f0.v2, log2e, neg_m_log2e));
                        psum0 += pe + po;
                        const float64_pair_t pp = {pe, po};
                        const bfloat128 pb = v_convert_f32_to_bf16_all_b(pp);
                        if (single_tile_last) {
                            m15_sm_b[g] = pb;
                        } else {
                            v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, pb);
                        }
                    }
                } else {
                    for (int g = g_beg; g < g_end; ++g) {
                        if ((active_mask & (1u << g)) == 0u) {
                            if (single_tile_last) m15_sm_b[g] = zb;
                            else v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, zb);
                            continue;
                        }
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m15_sm_b[g]);
                        const float64 pe = m15_exp2_le0_64(v_f32_mac_b(f0.v1, log2e, neg_m_log2e));
                        const float64 po = m15_exp2_le0_64(v_f32_mac_b(f0.v2, log2e, neg_m_log2e));
                        psum0 += pe + po;
                        const float64_pair_t pp = {pe, po};
                        const bfloat128 pb = v_convert_f32_to_bf16_all_b(pp);
                        if (single_tile_last) {
                            m15_sm_b[g] = pb;
                        } else {
                            v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, pb);
                        }
                    }
                }
                l_tile = m5_r_sum64(psum0 + psum1);
            } else if (!single_tile_last) {
                for (int g = g_beg; g < g_end; ++g) {
                    v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, zb);
                }
            }

            const float64 l_new = v_f32_mac_b(l_old, alp, l_tile);
            if (single_tile_last) {
                const float64 safe_l = v_f32_max_b(l_new, (float64)1.0e-30f);
                const float64 inv_l = m15_recip_fast64(safe_l);
                const float64_pair_t ip = {inv_l, inv_l};
                const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ip);
                for (int g = 0; g < g_beg; ++g) v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, zb);
                int g = g_beg;
                for (; g + 3 < g_end; g += 4) {
                    v_bf16_st_tnsr((int5){(g + 0) << 7, m, kvh, 0, 0}, probs, m15_sm_b[g + 0] * inv_b);
                    v_bf16_st_tnsr((int5){(g + 1) << 7, m, kvh, 0, 0}, probs, m15_sm_b[g + 1] * inv_b);
                    v_bf16_st_tnsr((int5){(g + 2) << 7, m, kvh, 0, 0}, probs, m15_sm_b[g + 2] * inv_b);
                    v_bf16_st_tnsr((int5){(g + 3) << 7, m, kvh, 0, 0}, probs, m15_sm_b[g + 3] * inv_b);
                }
                for (; g < g_end; ++g) v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, m15_sm_b[g] * inv_b);
                for (int g2 = g_end; g2 < n128; ++g2) v_bf16_st_tnsr((int5){g2 << 7, m, kvh, 0, 0}, probs, zb);
            } else {
                for (int g = 0; g < g_beg; ++g) v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, zb);
                for (int g = g_end; g < n128; ++g) v_bf16_st_tnsr((int5){g << 7, m, kvh, 0, 0}, probs, zb);
            }
            v_f32_st_tnsr(mlc, m_out, m_new);
            v_f32_st_tnsr(mlc, l_out, single_tile_last ? (float64)1.0f : l_new);
            v_f32_st_tnsr(mlc, alpha, alp);
        }
    }
}
