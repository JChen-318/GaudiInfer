// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Online-Softmax PV Accumulator + Final Attention Gate (sigmoid) + FP8 Row-Quant for o_proj.
// Optimized: 4-row unroll (mode 0) + 4-head unroll (is_last) + bfloat128 amax + fast recip!
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_og_buf[32];  // 32 heads * 256 B = 8,192 B

static inline minifloat256 m15_og_pack_f8_2(bfloat128 a, bfloat128 b) {
    const bfloat128_pair_t p = {a, b};
    return v_convert_bf16_to_f8_all_b(p, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

void main(tensor pv_out, tensor alpha, tensor l_vec, tensor o_acc, tensor g_sig,
          tensor o_f8, tensor o_sc, int tile_idx, int is_last)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (!is_last) {
        for (int kvh = start[1]; kvh < end[1]; ++kvh) {
            int m = start[0];
            if (tile_idx == 0) {
                for (; m + 3 < end[0]; m += 4) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, pv_out, SW_L0CS));
                    v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, o_acc, p0.v1); v_f32_st_tnsr((int5){64, m + 0, kvh, 0, 0}, o_acc, p0.v2);
                    v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, o_acc, p1.v1); v_f32_st_tnsr((int5){64, m + 1, kvh, 0, 0}, o_acc, p1.v2);
                    v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, o_acc, p2.v1); v_f32_st_tnsr((int5){64, m + 2, kvh, 0, 0}, o_acc, p2.v2);
                    v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, o_acc, p3.v1); v_f32_st_tnsr((int5){64, m + 3, kvh, 0, 0}, o_acc, p3.v2);
                }
                for (; m < end[0]; ++m) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m, kvh, 0, 0}, pv_out, SW_L0CS));
                    v_f32_st_tnsr((int5){0, m, kvh, 0, 0}, o_acc, p0.v1);
                    v_f32_st_tnsr((int5){64, m, kvh, 0, 0}, o_acc, p0.v2);
                }
            } else {
                for (; m + 3 < end[0]; m += 4) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 a0 = v_f32_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, alpha, SW_L0CS);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, alpha, SW_L0CS);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, alpha, SW_L0CS);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, alpha, SW_L0CS);
                    const float64 o0l = v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0, m + 0, kvh, 0, 0}, o_acc), p0.v1);
                    const float64 o0h = v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m + 0, kvh, 0, 0}, o_acc), p0.v2);
                    const float64 o1l = v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){0, m + 1, kvh, 0, 0}, o_acc), p1.v1);
                    const float64 o1h = v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){64, m + 1, kvh, 0, 0}, o_acc), p1.v2);
                    const float64 o2l = v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){0, m + 2, kvh, 0, 0}, o_acc), p2.v1);
                    const float64 o2h = v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){64, m + 2, kvh, 0, 0}, o_acc), p2.v2);
                    const float64 o3l = v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){0, m + 3, kvh, 0, 0}, o_acc), p3.v1);
                    const float64 o3h = v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){64, m + 3, kvh, 0, 0}, o_acc), p3.v2);
                    v_f32_st_tnsr((int5){0, m + 0, kvh, 0, 0}, o_acc, o0l); v_f32_st_tnsr((int5){64, m + 0, kvh, 0, 0}, o_acc, o0h);
                    v_f32_st_tnsr((int5){0, m + 1, kvh, 0, 0}, o_acc, o1l); v_f32_st_tnsr((int5){64, m + 1, kvh, 0, 0}, o_acc, o1h);
                    v_f32_st_tnsr((int5){0, m + 2, kvh, 0, 0}, o_acc, o2l); v_f32_st_tnsr((int5){64, m + 2, kvh, 0, 0}, o_acc, o2h);
                    v_f32_st_tnsr((int5){0, m + 3, kvh, 0, 0}, o_acc, o3l); v_f32_st_tnsr((int5){64, m + 3, kvh, 0, 0}, o_acc, o3h);
                }
                for (; m < end[0]; ++m) {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m, kvh, 0, 0}, pv_out, SW_L0CS));
                    const float64 a0 = v_f32_ld_tnsr_b((int5){0, m, kvh, 0, 0}, alpha, SW_L0CS);
                    v_f32_st_tnsr((int5){0, m, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0, m, kvh, 0, 0}, o_acc), p0.v1));
                    v_f32_st_tnsr((int5){64, m, kvh, 0, 0}, o_acc, v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m, kvh, 0, 0}, o_acc), p0.v2));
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
                const bfloat128 y0 = v_bf16_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, pv_out, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y1 = v_bf16_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, pv_out, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y2 = v_bf16_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, pv_out, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y3 = v_bf16_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, pv_out, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                m15_og_buf[h + 0] = y0; m15_og_buf[h + 1] = y1;
                m15_og_buf[h + 2] = y2; m15_og_buf[h + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2));
                mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
            }
        } else {
            for (int h = 0; h < 32; h += 4) {
                const int k0 = h >> 4, m0 = t * 16 + (h & 15);
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, pv_out, SW_L0CS));
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, pv_out, SW_L0CS));
                const float64 il0 = m15_recip_fast64(v_f32_max_b(v_f32_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, l_vec, SW_L0CS), (float64)1.0e-30f));
                const float64 il1 = m15_recip_fast64(v_f32_max_b(v_f32_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, l_vec, SW_L0CS), (float64)1.0e-30f));
                const float64 il2 = m15_recip_fast64(v_f32_max_b(v_f32_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, l_vec, SW_L0CS), (float64)1.0e-30f));
                const float64 il3 = m15_recip_fast64(v_f32_max_b(v_f32_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, l_vec, SW_L0CS), (float64)1.0e-30f));
                const float64 a0 = v_f32_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, alpha, SW_L0CS);
                const float64 a1 = v_f32_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, alpha, SW_L0CS);
                const float64 a2 = v_f32_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, alpha, SW_L0CS);
                const float64 a3 = v_f32_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, alpha, SW_L0CS);
                const float64_pair_t o0 = {v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){0, m0 + 0, k0, 0, 0}, o_acc, SW_L0CS), p0.v1) * il0,
                                           v_f32_mac_b(a0, v_f32_ld_tnsr_b((int5){64, m0 + 0, k0, 0, 0}, o_acc, SW_L0CS), p0.v2) * il0};
                const float64_pair_t o1 = {v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){0, m0 + 1, k0, 0, 0}, o_acc, SW_L0CS), p1.v1) * il1,
                                           v_f32_mac_b(a1, v_f32_ld_tnsr_b((int5){64, m0 + 1, k0, 0, 0}, o_acc, SW_L0CS), p1.v2) * il1};
                const float64_pair_t o2 = {v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){0, m0 + 2, k0, 0, 0}, o_acc, SW_L0CS), p2.v1) * il2,
                                           v_f32_mac_b(a2, v_f32_ld_tnsr_b((int5){64, m0 + 2, k0, 0, 0}, o_acc, SW_L0CS), p2.v2) * il2};
                const float64_pair_t o3 = {v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){0, m0 + 3, k0, 0, 0}, o_acc, SW_L0CS), p3.v1) * il3,
                                           v_f32_mac_b(a3, v_f32_ld_tnsr_b((int5){64, m0 + 3, k0, 0, 0}, o_acc, SW_L0CS), p3.v2) * il3};
                const bfloat128 y0 = v_convert_f32_to_bf16_all_b(o0) * v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y1 = v_convert_f32_to_bf16_all_b(o1) * v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y2 = v_convert_f32_to_bf16_all_b(o2) * v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y3 = v_convert_f32_to_bf16_all_b(o3) * v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                m15_og_buf[h + 0] = y0; m15_og_buf[h + 1] = y1;
                m15_og_buf[h + 2] = y2; m15_og_buf[h + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2));
                mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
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
            const minifloat256 q0 = m15_og_pack_f8_2(m15_og_buf[h + 0] * inv_b, m15_og_buf[h + 1] * inv_b);
            const minifloat256 q1 = m15_og_pack_f8_2(m15_og_buf[h + 2] * inv_b, m15_og_buf[h + 3] * inv_b);
            v_f8_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, o_f8, q0);
            v_f8_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, o_f8, q1);
        }
    }
}
