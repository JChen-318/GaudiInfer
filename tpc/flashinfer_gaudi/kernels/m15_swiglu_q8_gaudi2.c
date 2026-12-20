// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Fused FP8-rescale + SwiGLU (silu(gate) * up) + Dynamic FP8 Row-Quant for down_proj.
// Optimized: 4-way unrolled + Direct-safe BF16_SIG4_LUT + VLM-cached w_sc (mode 0) + bfloat128 amax!
//   mode == 0 (grid=[24, T_grp]): splits F across 24 TPCs, caches w_sc ONCE in VLM, writes y_bf16 + cmax.
//   mode == 1 (grid=[24, T_grp]): reduces 24 chunk maxes -> y_sc[1, T] and 4-way quantizes y_bf16 -> y_f8.
//   mode == 2 (grid=[T]):         1-tok/TPC VLM SwiGLU + Q8 (zero y_bf16/cmax HBM traffic).
#include "m15_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 m15_sw_vlm[312];   // 78 KiB (mode 2: 2x156 vecs; mode 0 aliases first 32 as wg/wu!)
#define M15_SW_WG(idx) (*((__local__ float64*)&m15_sw_vlm[idx]))
#define M15_SW_WU(idx) (*((__local__ float64*)&m15_sw_vlm[16 + (idx)]))

static inline minifloat256 m15_sw_pack_f8_2(bfloat128 a, bfloat128 b) {
    const bfloat128_pair_t p = {a, b};
    return v_convert_bf16_to_f8_all_b(p, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

static inline bfloat128 m15_sw_rescale_1(bfloat128 raw, float64 xs, float64 w0, float64 w1) {
    float64_pair_t f = v_convert_bf16_to_f32_all_b(raw);
    f.v1 = (f.v1 * xs) * w0;
    f.v2 = (f.v2 * xs) * w1;
    return v_convert_f32_to_bf16_all_b(f);
}

static inline bfloat128 m15_sw_rescale_bf16(bfloat128 raw, bfloat128 xsb, bfloat128 ws) {
    return (raw * xsb) * ws;
}

void main(tensor gu_raw, tensor x_sc, tensor w_sc, tensor y_bf16, tensor cmax,
          tensor y_f8, tensor y_sc, int mode, int use_fp8)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(y_bf16, 0);
    const int n128 = F >> 7;   // 156 for F=19968
    const int n256 = F >> 8;   // 78
    const int nchk = 24;
    const int per = (n256 + nchk - 1) / nchk;  // 4 pairs = 8 vecs per TPC

    if (mode == 2) {
        bfloat128 tab0, tab1;
        bf16_sig_lut_init(&tab0, &tab1);
        const int pairs = n128 & ~1;
        const int pbulk = pairs & ~3;
        if (use_fp8 == 2) {
            int t = start[0];
            if (n128 <= 156) {
                const int hbulk = n128 & ~1;
                for (; t + 1 < end[0]; t += 2) {
                    const float64 xf0 = v_f32_ld_tnsr_b((int5){0, t + 0, 0, 0, 0}, x_sc);
                    const float64 xf1 = v_f32_ld_tnsr_b((int5){0, t + 1, 0, 0, 0}, x_sc);
                    const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0, xf0});
                    const bfloat128 xb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf1, xf1});
                    bfloat128 m00 = 0, m01 = 0, m10 = 0, m11 = 0;
                    #pragma loop_unroll(1)
                    for (int g = 0; g < hbulk; g += 2) {
                        const int d0 = g << 7;
                        const bfloat128 wg0 = v_bf16_ld_tnsr_b((int5){d0,       0, 0, 0, 0}, w_sc);
                        const bfloat128 wg1 = v_bf16_ld_tnsr_b((int5){d0 + 128, 0, 0, 0, 0}, w_sc);
                        const bfloat128 wu0 = v_bf16_ld_tnsr_b((int5){F + d0,       0, 0, 0, 0}, w_sc);
                        const bfloat128 wu1 = v_bf16_ld_tnsr_b((int5){F + d0 + 128, 0, 0, 0, 0}, w_sc);
                        const bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d0,       t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wg0;
                        const bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d0 + 128, t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wg1;
                        const bfloat128 rg2 = (v_bf16_ld_tnsr_b((int5){d0,       t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wg0;
                        const bfloat128 rg3 = (v_bf16_ld_tnsr_b((int5){d0 + 128, t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wg1;
                        const bfloat128 ru0 = (v_bf16_ld_tnsr_b((int5){F + d0,       t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wu0;
                        const bfloat128 ru1 = (v_bf16_ld_tnsr_b((int5){F + d0 + 128, t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wu1;
                        const bfloat128 ru2 = (v_bf16_ld_tnsr_b((int5){F + d0,       t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wu0;
                        const bfloat128 ru3 = (v_bf16_ld_tnsr_b((int5){F + d0 + 128, t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wu1;
                        bfloat128 s0, s1, s2, s3;
                        BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
                        const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
                        const bfloat128 y2 = (rg2 * s2) * ru2, y3 = (rg3 * s3) * ru3;
                        m15_sw_vlm[g + 0] = y0; m15_sw_vlm[g + 1] = y1;
                        m15_sw_vlm[156 + g + 0] = y2; m15_sw_vlm[156 + g + 1] = y3;
                        m00 = v_bf16_max_b(m00, v_bf16_abs_b(y0)); m01 = v_bf16_max_b(m01, v_bf16_abs_b(y1));
                        m10 = v_bf16_max_b(m10, v_bf16_abs_b(y2)); m11 = v_bf16_max_b(m11, v_bf16_abs_b(y3));
                    }
                    for (int g = hbulk; g < n128; ++g) {
                        const int d = g << 7;
                        const bfloat128 wg = v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, w_sc);
                        const bfloat128 wu = v_bf16_ld_tnsr_b((int5){F + d, 0, 0, 0, 0}, w_sc);
                        const bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d, t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wg;
                        const bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d, t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wg;
                        const bfloat128 ru0 = (v_bf16_ld_tnsr_b((int5){F + d, t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wu;
                        const bfloat128 ru1 = (v_bf16_ld_tnsr_b((int5){F + d, t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wu;
                        bfloat128 s0, s1;
                        BF16_SIG2_LUT(rg0, rg1, tab0, tab1, s0, s1);
                        const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
                        m15_sw_vlm[g] = y0; m15_sw_vlm[156 + g] = y1;
                        m00 = v_bf16_max_b(m00, v_bf16_abs_b(y0)); m10 = v_bf16_max_b(m10, v_bf16_abs_b(y1));
                    }
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m00, m01));
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m10, m11));
                    const float64 sc0 = (m5_r_max64(v_f32_max_b(f0.v1, f0.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                    const float64 sc1 = (m5_r_max64(v_f32_max_b(f1.v1, f1.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                    const float64 is0 = m15_recip_fast64(sc0), is1 = m15_recip_fast64(sc1);
                    const bfloat128 ib0 = v_convert_f32_to_bf16_all_b((float64_pair_t){is0, is0});
                    const bfloat128 ib1 = v_convert_f32_to_bf16_all_b((float64_pair_t){is1, is1});
                    v_f32_st_tnsr((int5){0, t + 0, 0, 0, 0}, y_sc, sc0);
                    v_f32_st_tnsr((int5){0, t + 1, 0, 0, 0}, y_sc, sc1);
                    #pragma loop_unroll(1)
                    for (int g = 0; g < pairs; g += 2) {
                        v_f8_st_tnsr((int5){g << 7, t + 0, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g] * ib0, m15_sw_vlm[g + 1] * ib0));
                        v_f8_st_tnsr((int5){g << 7, t + 1, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[156 + g] * ib1, m15_sw_vlm[156 + g + 1] * ib1));
                    }
                }
            }
            for (; t < end[0]; ++t) {
                const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_sc);
                const bfloat128 xsb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf});
                bfloat128 mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
                const int bulk = n128 & ~3;
                #pragma loop_unroll(1)
                for (int g = 0; g < bulk; g += 4) {
                    const int d0 = g << 7;
                    bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d0 + 0,   t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){d0 + 0,   0, 0, 0, 0}, w_sc);
                    bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){d0 + 128, 0, 0, 0, 0}, w_sc);
                    bfloat128 rg2 = (v_bf16_ld_tnsr_b((int5){d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){d0 + 256, 0, 0, 0, 0}, w_sc);
                    bfloat128 rg3 = (v_bf16_ld_tnsr_b((int5){d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){d0 + 384, 0, 0, 0, 0}, w_sc);
                    bfloat128 ru0 = (v_bf16_ld_tnsr_b((int5){F + d0 + 0,   t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){F + d0 + 0,   0, 0, 0, 0}, w_sc);
                    bfloat128 ru1 = (v_bf16_ld_tnsr_b((int5){F + d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){F + d0 + 128, 0, 0, 0, 0}, w_sc);
                    bfloat128 ru2 = (v_bf16_ld_tnsr_b((int5){F + d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){F + d0 + 256, 0, 0, 0, 0}, w_sc);
                    bfloat128 ru3 = (v_bf16_ld_tnsr_b((int5){F + d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){F + d0 + 384, 0, 0, 0, 0}, w_sc);
                    bfloat128 s0, s1, s2, s3;
                    BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
                    const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
                    const bfloat128 y2 = (rg2 * s2) * ru2, y3 = (rg3 * s3) * ru3;
                    m15_sw_vlm[g + 0] = y0; m15_sw_vlm[g + 1] = y1; m15_sw_vlm[g + 2] = y2; m15_sw_vlm[g + 3] = y3;
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0)); mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                    mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2)); mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
                }
                for (int g = bulk; g < n128; ++g) {
                    const int d = g << 7;
                    bfloat128 rg = (v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, w_sc);
                    bfloat128 ru = (v_bf16_ld_tnsr_b((int5){F + d, t, 0, 0, 0}, gu_raw, SW_L0CS) * xsb) * v_bf16_ld_tnsr_b((int5){F + d, 0, 0, 0, 0}, w_sc);
                    bfloat128 s0; BF16_SIG1_LUT(rg, tab0, tab1, s0);
                    const bfloat128 yb = (rg * s0) * ru;
                    m15_sw_vlm[g] = yb; mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
                }
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_max_b(mx0, mx1), v_bf16_max_b(mx2, mx3)));
                const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                const float64 inv_s = m15_recip_fast64(sc_v);
                const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
                v_f32_st_tnsr((int5){0, t, 0, 0, 0}, y_sc, sc_v);
                #pragma loop_unroll(1)
                for (int g = 0; g < pbulk; g += 4) {
                    v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g] * inv_b, m15_sw_vlm[g + 1] * inv_b));
                    v_f8_st_tnsr((int5){(g + 2) << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g + 2] * inv_b, m15_sw_vlm[g + 3] * inv_b));
                }
                for (int g = pbulk; g < pairs; g += 2) {
                    v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g] * inv_b, m15_sw_vlm[g + 1] * inv_b));
                }
            }
            return;
        }
        for (int t = start[0]; t < end[0]; ++t) {
            bfloat128 xsb = (bfloat128)0;
            if (use_fp8) {
                const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_sc);
                xsb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf});
            }
            bfloat128 mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
            const int bulk = n128 & ~3;
            if (use_fp8) {
                #pragma loop_unroll(1)
                for (int g = 0; g < bulk; g += 4) {
                    const int d0 = g << 7, d1 = d0 + 128, d2 = d0 + 256, d3 = d0 + 384;
                    bfloat128 rg0 = v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg1 = v_bf16_ld_tnsr_b((int5){d1, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg2 = v_bf16_ld_tnsr_b((int5){d2, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg3 = v_bf16_ld_tnsr_b((int5){d3, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru0 = v_bf16_ld_tnsr_b((int5){F + d0, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru1 = v_bf16_ld_tnsr_b((int5){F + d1, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru2 = v_bf16_ld_tnsr_b((int5){F + d2, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru3 = v_bf16_ld_tnsr_b((int5){F + d3, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    rg0 = m15_sw_rescale_bf16(rg0, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){d0, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){d0 + 64, 0, 0, 0, 0}, w_sc)}));
                    rg1 = m15_sw_rescale_bf16(rg1, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){d1, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){d1 + 64, 0, 0, 0, 0}, w_sc)}));
                    rg2 = m15_sw_rescale_bf16(rg2, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){d2, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){d2 + 64, 0, 0, 0, 0}, w_sc)}));
                    rg3 = m15_sw_rescale_bf16(rg3, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){d3, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){d3 + 64, 0, 0, 0, 0}, w_sc)}));
                    ru0 = m15_sw_rescale_bf16(ru0, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){F + d0, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){F + d0 + 64, 0, 0, 0, 0}, w_sc)}));
                    ru1 = m15_sw_rescale_bf16(ru1, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){F + d1, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){F + d1 + 64, 0, 0, 0, 0}, w_sc)}));
                    ru2 = m15_sw_rescale_bf16(ru2, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){F + d2, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){F + d2 + 64, 0, 0, 0, 0}, w_sc)}));
                    ru3 = m15_sw_rescale_bf16(ru3, xsb, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){F + d3, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){F + d3 + 64, 0, 0, 0, 0}, w_sc)}));
                    bfloat128 s0, s1, s2, s3;
                    BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
                    const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
                    const bfloat128 y2 = (rg2 * s2) * ru2, y3 = (rg3 * s3) * ru3;
                    m15_sw_vlm[g + 0] = y0; m15_sw_vlm[g + 1] = y1; m15_sw_vlm[g + 2] = y2; m15_sw_vlm[g + 3] = y3;
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0)); mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                    mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2)); mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
                }
            } else {
                #pragma loop_unroll(1)
                for (int g = 0; g < bulk; g += 4) {
                    const int d0 = g << 7;
                    bfloat128 rg0 = v_bf16_ld_tnsr_b((int5){d0 + 0,   t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg1 = v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg2 = v_bf16_ld_tnsr_b((int5){d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg3 = v_bf16_ld_tnsr_b((int5){d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru0 = v_bf16_ld_tnsr_b((int5){F + d0 + 0,   t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru1 = v_bf16_ld_tnsr_b((int5){F + d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru2 = v_bf16_ld_tnsr_b((int5){F + d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru3 = v_bf16_ld_tnsr_b((int5){F + d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 s0, s1, s2, s3;
                    BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
                    const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
                    const bfloat128 y2 = (rg2 * s2) * ru2, y3 = (rg3 * s3) * ru3;
                    m15_sw_vlm[g + 0] = y0; m15_sw_vlm[g + 1] = y1; m15_sw_vlm[g + 2] = y2; m15_sw_vlm[g + 3] = y3;
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0)); mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                    mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2)); mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
                }
            }
            for (int g = bulk; g < n128; ++g) {
                const int d = g << 7;
                bfloat128 rg = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, gu_raw, SW_L0CS);
                bfloat128 ru = v_bf16_ld_tnsr_b((int5){F + d, t, 0, 0, 0}, gu_raw, SW_L0CS);
                if (use_fp8) {
                    const bfloat128 wg = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){d, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){d + 64, 0, 0, 0, 0}, w_sc)});
                    const bfloat128 wu = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_ld_tnsr_b((int5){F + d, 0, 0, 0, 0}, w_sc), v_f32_ld_tnsr_b((int5){F + d + 64, 0, 0, 0, 0}, w_sc)});
                    rg = m15_sw_rescale_bf16(rg, xsb, wg);
                    ru = m15_sw_rescale_bf16(ru, xsb, wu);
                }
                bfloat128 s0;
                BF16_SIG1_LUT(rg, tab0, tab1, s0);
                const bfloat128 yb = (rg * s0) * ru;
                m15_sw_vlm[g] = yb;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
            }
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(
                v_bf16_max_b(v_bf16_max_b(mx0, mx1), v_bf16_max_b(mx2, mx3)));
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m15_recip_fast64(sc_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, y_sc, sc_v);
            #pragma loop_unroll(1)
            for (int g = 0; g < pbulk; g += 4) {
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g + 0] * inv_b, m15_sw_vlm[g + 1] * inv_b));
                v_f8_st_tnsr((int5){(g + 2) << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g + 2] * inv_b, m15_sw_vlm[g + 3] * inv_b));
            }
            for (int g = pbulk; g < pairs; g += 2) {
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(m15_sw_vlm[g + 0] * inv_b, m15_sw_vlm[g + 1] * inv_b));
            }
        }
        return;
    }

    if (mode == 0) {
        bfloat128 tab0, tab1;
        bf16_sig_lut_init(&tab0, &tab1);
        for (int c = start[0]; c < end[0]; ++c) {
            const int p0 = c * per;
            int p1 = p0 + per;
            if (p1 > n256) p1 = n256;
            const int nvec = (p1 - p0) * 2;
            const int d_base = p0 << 8;
            if (use_fp8) {
                for (int i = 0; i < nvec; ++i) {
                    const int d = d_base + (i << 7);
                    M15_SW_WG(i * 2 + 0) = v_f32_ld_tnsr_b((int5){d, 0, 0, 0, 0}, w_sc);
                    M15_SW_WG(i * 2 + 1) = v_f32_ld_tnsr_b((int5){d + 64, 0, 0, 0, 0}, w_sc);
                    M15_SW_WU(i * 2 + 0) = v_f32_ld_tnsr_b((int5){F + d, 0, 0, 0, 0}, w_sc);
                    M15_SW_WU(i * 2 + 1) = v_f32_ld_tnsr_b((int5){F + d + 64, 0, 0, 0, 0}, w_sc);
                }
            }
            for (int t = start[1]; t < end[1]; ++t) {
                float64 xs = (float64)1.0f;
                if (use_fp8) {
                    xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_sc));
                }
                bfloat128 mx0 = 0, mx1 = 0;
                const int vb = nvec & ~3;
                for (int i = 0; i < vb; i += 4) {
                    const int d0 = d_base + (i << 7);
                    bfloat128 rg0 = v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg1 = v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg2 = v_bf16_ld_tnsr_b((int5){d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 rg3 = v_bf16_ld_tnsr_b((int5){d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru0 = v_bf16_ld_tnsr_b((int5){F + d0, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru1 = v_bf16_ld_tnsr_b((int5){F + d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru2 = v_bf16_ld_tnsr_b((int5){F + d0 + 256, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru3 = v_bf16_ld_tnsr_b((int5){F + d0 + 384, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    if (use_fp8) {
                        rg0 = m15_sw_rescale_1(rg0, xs, M15_SW_WG(i * 2 + 0), M15_SW_WG(i * 2 + 1));
                        rg1 = m15_sw_rescale_1(rg1, xs, M15_SW_WG(i * 2 + 2), M15_SW_WG(i * 2 + 3));
                        rg2 = m15_sw_rescale_1(rg2, xs, M15_SW_WG(i * 2 + 4), M15_SW_WG(i * 2 + 5));
                        rg3 = m15_sw_rescale_1(rg3, xs, M15_SW_WG(i * 2 + 6), M15_SW_WG(i * 2 + 7));
                        ru0 = m15_sw_rescale_1(ru0, xs, M15_SW_WU(i * 2 + 0), M15_SW_WU(i * 2 + 1));
                        ru1 = m15_sw_rescale_1(ru1, xs, M15_SW_WU(i * 2 + 2), M15_SW_WU(i * 2 + 3));
                        ru2 = m15_sw_rescale_1(ru2, xs, M15_SW_WU(i * 2 + 4), M15_SW_WU(i * 2 + 5));
                        ru3 = m15_sw_rescale_1(ru3, xs, M15_SW_WU(i * 2 + 6), M15_SW_WU(i * 2 + 7));
                    }
                    bfloat128 s0, s1, s2, s3;
                    BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
                    const bfloat128 y0 = (rg0 * s0) * ru0;
                    const bfloat128 y1 = (rg1 * s1) * ru1;
                    const bfloat128 y2 = (rg2 * s2) * ru2;
                    const bfloat128 y3 = (rg3 * s3) * ru3;
                    v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, y_bf16, y0);
                    v_bf16_st_tnsr((int5){d0 + 128, t, 0, 0, 0}, y_bf16, y1);
                    v_bf16_st_tnsr((int5){d0 + 256, t, 0, 0, 0}, y_bf16, y2);
                    v_bf16_st_tnsr((int5){d0 + 384, t, 0, 0, 0}, y_bf16, y3);
                    mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
                    mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
                }
                for (int i = vb; i < nvec; ++i) {
                    const int d = d_base + (i << 7);
                    bfloat128 rg = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    bfloat128 ru = v_bf16_ld_tnsr_b((int5){F + d, t, 0, 0, 0}, gu_raw, SW_L0CS);
                    if (use_fp8) {
                        rg = m15_sw_rescale_1(rg, xs, M15_SW_WG(i * 2 + 0), M15_SW_WG(i * 2 + 1));
                        ru = m15_sw_rescale_1(ru, xs, M15_SW_WU(i * 2 + 0), M15_SW_WU(i * 2 + 1));
                    }
                    bfloat128 s0;
                    BF16_SIG1_LUT(rg, tab0, tab1, s0);
                    const bfloat128 yb = (rg * s0) * ru;
                    v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, y_bf16, yb);
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
                }
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
                v_f32_st_tnsr((int5){0, c, t, 0, 0}, cmax, m5_r_max64(v_f32_max_b(mf.v1, mf.v2)));
            }
        }
    } else {
        for (int t = start[1]; t < end[1]; ++t) {
            float mx = 0.0f;
            for (int c = 0; c < nchk; ++c) {
                const float v = s_f32_ld_g((__global__ float*)gen_addr((int5){0, c, t, 0, 0}, cmax));
                if (v > mx) mx = v;
            }
            const float64 sc_f = (float64)((mx + 1.0e-8f) * (1.0f / 240.0f));
            const float64 inv_s = m15_recip_fast64(sc_f);
            const float64_pair_t ip = {inv_s, inv_s};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ip);
            for (int c = start[0]; c < end[0]; ++c) {
                if (c == 0) v_f32_st_tnsr((int5){0, t, 0, 0, 0}, y_sc, sc_f);
                const int p0 = c * per;
                int p1 = p0 + per;
                if (p1 > n256) p1 = n256;
                for (int p = p0; p < p1; ++p) {
                    const int d0 = p << 8;
                    const bfloat128 y0 = v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, y_bf16, SW_L0CS);
                    const bfloat128 y1 = v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, y_bf16, SW_L0CS);
                    v_f8_st_tnsr((int5){d0, t, 0, 0, 0}, y_f8, m15_sw_pack_f8_2(y0 * inv_b, y1 * inv_b));
                }
            }
        }
    }
}
