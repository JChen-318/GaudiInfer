// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Online-Softmax PV Accumulator + Final Attention Gate + FP8 Quant for FP8-attention path!
// Reads (alpha_eff, beta_eff) from ab_in lanes 0 and 1 (pre-multiplied by inv_sv, and pre-divided by l_new on is_last!).
// Supports BOTH bf16 pv_out (from *_f8bf) and single-tile/multi-tile fusion with zero recip/l_vec reads!
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_ogf_buf[32];

static inline minifloat256 m15_ogf_pack_f8_2(bfloat128 a, bfloat128 b) {
    const bfloat128_pair_t p = {a, b};
    return v_convert_bf16_to_f8_all_b(p, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

void main(tensor pv_out, tensor ab_in, tensor o_acc, tensor g_sig,
          tensor o_f8, tensor o_sc, int tile_idx, int is_last)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    if (!is_last) {
        for (int kvh = start[1]; kvh < end[1]; ++kvh) {
            int m = start[0];
            if (tile_idx == 0) {
                for (; m + 3 < end[0]; m += 4) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 b0 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, ab_in, SW_L0CS), 1);
                    const float64 b1 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, ab_in, SW_L0CS), 1);
                    const float64 b2 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, ab_in, SW_L0CS), 1);
                    const float64 b3 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, ab_in, SW_L0CS), 1);
                    v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, o_acc, p0.v1 * b0); v_f32_st_tnsr((int5){64, m + 0, kvh, 0, 0}, o_acc, p0.v2 * b0);
                    v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, o_acc, p1.v1 * b1); v_f32_st_tnsr((int5){64, m + 1, kvh, 0, 0}, o_acc, p1.v2 * b1);
                    v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, o_acc, p2.v1 * b2); v_f32_st_tnsr((int5){64, m + 2, kvh, 0, 0}, o_acc, p2.v2 * b2);
                    v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, o_acc, p3.v1 * b3); v_f32_st_tnsr((int5){64, m + 3, kvh, 0, 0}, o_acc, p3.v2 * b3);
                }
                for (; m < end[0]; ++m) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 b0 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m, kvh, 0, 0}, ab_in, SW_L0CS), 1);
                    v_f32_st_tnsr((int5){0, m, kvh, 0, 0}, o_acc, p0.v1 * b0);
                    v_f32_st_tnsr((int5){64, m, kvh, 0, 0}, o_acc, p0.v2 * b0);
                }
            } else {
                for (; m + 3 < end[0]; m += 4) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 ab0 = v_f32_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, ab_in, SW_L0CS);
                    const float64 ab1 = v_f32_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, ab_in, SW_L0CS);
                    const float64 ab2 = v_f32_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, ab_in, SW_L0CS);
                    const float64 ab3 = v_f32_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, ab_in, SW_L0CS);
                    const float64 a0 = v_broadcast_element_f32(ab0, 0), b0 = v_broadcast_element_f32(ab0, 1);
                    const float64 a1 = v_broadcast_element_f32(ab1, 0), b1 = v_broadcast_element_f32(ab1, 1);
                    const float64 a2 = v_broadcast_element_f32(ab2, 0), b2 = v_broadcast_element_f32(ab2, 1);
                    const float64 a3 = v_broadcast_element_f32(ab3, 0), b3 = v_broadcast_element_f32(ab3, 1);
                    v_f32_st_tnsr((int5){0,  m + 0, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0,  m + 0, kvh, 0, 0}, o_acc), p0.v1 * b0));
                    v_f32_st_tnsr((int5){64, m + 0, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m + 0, kvh, 0, 0}, o_acc), p0.v2 * b0));
                    v_f32_st_tnsr((int5){0,  m + 1, kvh, 0, 0}, o_acc, v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){0,  m + 1, kvh, 0, 0}, o_acc), p1.v1 * b1));
                    v_f32_st_tnsr((int5){64, m + 1, kvh, 0, 0}, o_acc, v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){64, m + 1, kvh, 0, 0}, o_acc), p1.v2 * b1));
                    v_f32_st_tnsr((int5){0,  m + 2, kvh, 0, 0}, o_acc, v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){0,  m + 2, kvh, 0, 0}, o_acc), p2.v1 * b2));
                    v_f32_st_tnsr((int5){64, m + 2, kvh, 0, 0}, o_acc, v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){64, m + 2, kvh, 0, 0}, o_acc), p2.v2 * b2));
                    v_f32_st_tnsr((int5){0,  m + 3, kvh, 0, 0}, o_acc, v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){0,  m + 3, kvh, 0, 0}, o_acc), p3.v1 * b3));
                    v_f32_st_tnsr((int5){64, m + 3, kvh, 0, 0}, o_acc, v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){64, m + 3, kvh, 0, 0}, o_acc), p3.v2 * b3));
                }
                for (; m < end[0]; ++m) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 ab0 = v_f32_ld_tnsr_b((int5){0, m, kvh, 0, 0}, ab_in, SW_L0CS);
                    const float64 a0 = v_broadcast_element_f32(ab0, 0), b0 = v_broadcast_element_f32(ab0, 1);
                    v_f32_st_tnsr((int5){0,  m, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0,  m, kvh, 0, 0}, o_acc), p0.v1 * b0));
                    v_f32_st_tnsr((int5){64, m, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m, kvh, 0, 0}, o_acc), p0.v2 * b0));
                }
            }
        }
        return;
    }

    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
        if (tile_idx == 0) {
            for (int h = 0; h < 32; h += 4) {
                const int k0 = h >> 4, m0 = t * 16 + (h & 15);
                const float64 b0 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, ab_in, SW_L0CS), 1);
                const float64 b1 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, ab_in, SW_L0CS), 1);
                const float64 b2 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, ab_in, SW_L0CS), 1);
                const float64 b3 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, ab_in, SW_L0CS), 1);
                const float64_pair_t bp0 = {b0, b0}, bp1 = {b1, b1}, bp2 = {b2, b2}, bp3 = {b3, b3};
                const bfloat128 y0 = (v_bf16_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, pv_out, SW_L0CS) * v_convert_f32_to_bf16_all_b(bp0)) *
                                     v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y1 = (v_bf16_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, pv_out, SW_L0CS) * v_convert_f32_to_bf16_all_b(bp1)) *
                                     v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y2 = (v_bf16_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, pv_out, SW_L0CS) * v_convert_f32_to_bf16_all_b(bp2)) *
                                     v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y3 = (v_bf16_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, pv_out, SW_L0CS) * v_convert_f32_to_bf16_all_b(bp3)) *
                                     v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                m15_ogf_buf[h + 0] = y0; m15_ogf_buf[h + 1] = y1;
                m15_ogf_buf[h + 2] = y2; m15_ogf_buf[h + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0)); mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2)); mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
            }
        } else {
            for (int h = 0; h < 32; h += 4) {
                const int k0 = h >> 4, m0 = t * 16 + (h & 15);
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, pv_out, SW_L0CS));
                const float64 ab0 = v_f32_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, ab_in, SW_L0CS);
                const float64 ab1 = v_f32_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, ab_in, SW_L0CS);
                const float64 ab2 = v_f32_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, ab_in, SW_L0CS);
                const float64 ab3 = v_f32_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, ab_in, SW_L0CS);
                const float64 a0 = v_broadcast_element_f32(ab0, 0), b0 = v_broadcast_element_f32(ab0, 1);
                const float64 a1 = v_broadcast_element_f32(ab1, 0), b1 = v_broadcast_element_f32(ab1, 1);
                const float64 a2 = v_broadcast_element_f32(ab2, 0), b2 = v_broadcast_element_f32(ab2, 1);
                const float64 a3 = v_broadcast_element_f32(ab3, 0), b3 = v_broadcast_element_f32(ab3, 1);
                const float64_pair_t o0 = {v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0,  m0 + 0, k0, 0, 0}, o_acc, SW_L0CS), p0.v1 * b0),
                                           v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m0 + 0, k0, 0, 0}, o_acc, SW_L0CS), p0.v2 * b0)};
                const float64_pair_t o1 = {v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){0,  m0 + 1, k0, 0, 0}, o_acc, SW_L0CS), p1.v1 * b1),
                                           v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){64, m0 + 1, k0, 0, 0}, o_acc, SW_L0CS), p1.v2 * b1)};
                const float64_pair_t o2 = {v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){0,  m0 + 2, k0, 0, 0}, o_acc, SW_L0CS), p2.v1 * b2),
                                           v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){64, m0 + 2, k0, 0, 0}, o_acc, SW_L0CS), p2.v2 * b2)};
                const float64_pair_t o3 = {v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){0,  m0 + 3, k0, 0, 0}, o_acc, SW_L0CS), p3.v1 * b3),
                                           v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){64, m0 + 3, k0, 0, 0}, o_acc, SW_L0CS), p3.v2 * b3)};
                const bfloat128 y0 = v_convert_f32_to_bf16_all_b(o0) * v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y1 = v_convert_f32_to_bf16_all_b(o1) * v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y2 = v_convert_f32_to_bf16_all_b(o2) * v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y3 = v_convert_f32_to_bf16_all_b(o3) * v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                m15_ogf_buf[h + 0] = y0; m15_ogf_buf[h + 1] = y1;
                m15_ogf_buf[h + 2] = y2; m15_ogf_buf[h + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0)); mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2)); mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
            }
        }
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(
            v_bf16_max_b(v_bf16_max_b(mx0, mx1), v_bf16_max_b(mx2, mx3)));
        const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m15_recip_fast64(sc_v);
        const float64_pair_t ip = {inv_s, inv_s};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ip);
        v_f32_st_tnsr((int5){0, t, 0, 0, 0}, o_sc, sc_v);
        for (int h = 0; h < 32; h += 4) {
            const minifloat256 q0 = m15_ogf_pack_f8_2(m15_ogf_buf[h + 0] * inv_b, m15_ogf_buf[h + 1] * inv_b);
            const minifloat256 q1 = m15_ogf_pack_f8_2(m15_ogf_buf[h + 2] * inv_b, m15_ogf_buf[h + 3] * inv_b);
            v_f8_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, o_f8, q0);
            v_f8_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, o_f8, q1);
        }
    }
}
