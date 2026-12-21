// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Fused FP8-rescale + Post-CenteredRMSNorm(eps=1e-8) + Residual Add
//   + Optional DFlash2 Tap Store + Next RMSNorm (Centered 1+w or Standard w) + Optional FP8 Row-Quant.
// Optimized: VLM-cached prev_wsc / post_nw_p1 / next_nw_pc (loaded ONCE per TPC!) + 4-way unroll +
//   v_bf16_mac_acc32_b RMS accumulations + native bfloat128 amax!
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_pan_buf[104];  // 26 KiB (2 tokens x 52 vecs for H=6656!)
__local__ bfloat128 m15_pan_pw1[52];   // 13 KiB (1 + post_nw)
__local__ bfloat128 m15_pan_nw[52];    // 13 KiB (c_off + next_nw)
__local__ bfloat128 m15_pan_wsc[52];   // 13 KiB (BF16 prev_wsc -> total 65 KiB <= 80 KiB VLM)

static inline minifloat256 m15_pan_pack_f8_2(bfloat128 a, bfloat128 b) {
    const bfloat128_pair_t p = {a, b};
    return v_convert_bf16_to_f8_all_b(p, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

void main(tensor prev_h, tensor raw, tensor prev_xsc, tensor prev_wsc, tensor post_nw, tensor next_nw,
          tensor h_out, tensor tap_out, tensor x_bf16, tensor x_f8, tensor x_sc,
          int rms_eps_bits, int post_eps_bits, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(prev_h, 0);
    const int n128 = H >> 7;  // 52 for H=6656
    const int bulk = n128 & ~3;
    const float rms_eps = as_float(rms_eps_bits);
    const float post_eps = as_float(post_eps_bits);
    const int use_fp8 = flags & 1;
    const int write_tap = (flags >> 1) & 1;
    const int next_centered = (flags >> 2) & 1;
    const int emit_bf16 = (flags >> 3) & 1;
    const int emit_q8 = (flags >> 4) & 1;
    const int skip_prev = (flags >> 5) & 1;
    const int tap_col = ((flags >> 8) & 7) * H;
    const int need_next = emit_bf16 | emit_q8;
    const float c_off = next_centered ? 1.0f : 0.0f;

    // Preload weights/scales ONCE per TPC!
    if (!skip_prev) {
        if (use_fp8) {
            for (int g = 0; g < n128; ++g) {
                const int d = g << 7;
                const float64_pair_t wp = {
                    v_f32_ld_tnsr_b((int5){d, 0, 0, 0, 0}, prev_wsc),
                    v_f32_ld_tnsr_b((int5){d + 64, 0, 0, 0, 0}, prev_wsc),
                };
                m15_pan_wsc[g] = v_convert_f32_to_bf16_all_b(wp);
            }
        }
        for (int g = 0; g < n128; ++g) {
            const float64_pair_t pw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g << 7, 0, 0, 0, 0}, post_nw));
            const float64_pair_t p1 = {pw.v1 + 1.0f, pw.v2 + 1.0f};
            m15_pan_pw1[g] = v_convert_f32_to_bf16_all_b(p1);
        }
    }
    if (need_next) {
        for (int g = 0; g < n128; ++g) {
            const float64_pair_t nw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){g << 7, 0, 0, 0, 0}, next_nw));
            const float64_pair_t nc = {nw.v1 + c_off, nw.v2 + c_off};
            m15_pan_nw[g] = v_convert_f32_to_bf16_all_b(nc);
        }
    }

    // Ultra-fast 2-token interleaved path (covers ALL prefill PAN calls including tap layers -> 100% bit-identical to m15_pan_2tok!)
    int t_start = start[0];
    if (!skip_prev && !emit_bf16 && emit_q8 && use_fp8 && n128 == 52) {
        const float inv_h = ink_srecip((float)H);
        for (; t_start + 1 < end[0]; t_start += 2) {
            const float64 xf0 = v_f32_ld_tnsr_b((int5){0, t_start + 0, 0, 0, 0}, prev_xsc);
            const float64 xf1 = v_f32_ld_tnsr_b((int5){0, t_start + 1, 0, 0, 0}, prev_xsc);
            const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0, xf0});
            const bfloat128 xb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf1, xf1});
            float128 s00 = {0}, s01 = {0}, s10 = {0}, s11 = {0};
            #pragma loop_unroll(1)
            for (int g = 0; g < 52; g += 2) {
                const int d = g << 7;
                const bfloat128 w0 = m15_pan_wsc[g + 0], w1 = m15_pan_wsc[g + 1];
                const bfloat128 y00 = (v_bf16_ld_tnsr_b((int5){d,       t_start + 0, 0, 0, 0}, raw) * xb0) * w0;
                const bfloat128 y01 = (v_bf16_ld_tnsr_b((int5){d + 128, t_start + 0, 0, 0, 0}, raw) * xb0) * w1;
                const bfloat128 y10 = (v_bf16_ld_tnsr_b((int5){d,       t_start + 1, 0, 0, 0}, raw) * xb1) * w0;
                const bfloat128 y11 = (v_bf16_ld_tnsr_b((int5){d + 128, t_start + 1, 0, 0, 0}, raw) * xb1) * w1;
                m15_pan_buf[g + 0] = y00;      m15_pan_buf[g + 1] = y01;
                m15_pan_buf[52 + g + 0] = y10; m15_pan_buf[52 + g + 1] = y11;
                s00 = v_bf16_mac_acc32_b(y00, y00, s00, 0); s01 = v_bf16_mac_acc32_b(y01, y01, s01, 0);
                s10 = v_bf16_mac_acc32_b(y10, y10, s10, 0); s11 = v_bf16_mac_acc32_b(y11, y11, s11, 0);
            }
            const float64 ip0f = m5_rsqrt64(m5_r_sum64((s00.v1 + s00.v2) + (s01.v1 + s01.v2)) * inv_h + post_eps);
            const float64 ip1f = m5_rsqrt64(m5_r_sum64((s10.v1 + s10.v2) + (s11.v1 + s11.v2)) * inv_h + post_eps);
            const bfloat128 ip0 = v_convert_f32_to_bf16_all_b((float64_pair_t){ip0f, ip0f});
            const bfloat128 ip1 = v_convert_f32_to_bf16_all_b((float64_pair_t){ip1f, ip1f});
            s00 = (float128){0}; s01 = (float128){0}; s10 = (float128){0}; s11 = (float128){0};
            bfloat128 mx0 = 0, mx1 = 0;
            #pragma loop_unroll(1)
            for (int g = 0; g < 52; g += 2) {
                const int d = g << 7;
                const bfloat128 p0 = m15_pan_pw1[g + 0], p1 = m15_pan_pw1[g + 1];
                const bfloat128 n0 = m15_pan_nw[g + 0],  n1 = m15_pan_nw[g + 1];
                const bfloat128 h00 = v_bf16_ld_tnsr_b((int5){d,       t_start + 0, 0, 0, 0}, prev_h) + (m15_pan_buf[g + 0] * ip0) * p0;
                const bfloat128 h01 = v_bf16_ld_tnsr_b((int5){d + 128, t_start + 0, 0, 0, 0}, prev_h) + (m15_pan_buf[g + 1] * ip0) * p1;
                const bfloat128 h10 = v_bf16_ld_tnsr_b((int5){d,       t_start + 1, 0, 0, 0}, prev_h) + (m15_pan_buf[52 + g + 0] * ip1) * p0;
                const bfloat128 h11 = v_bf16_ld_tnsr_b((int5){d + 128, t_start + 1, 0, 0, 0}, prev_h) + (m15_pan_buf[52 + g + 1] * ip1) * p1;
                v_bf16_st_tnsr((int5){d,       t_start + 0, 0, 0, 0}, h_out, h00);
                v_bf16_st_tnsr((int5){d + 128, t_start + 0, 0, 0, 0}, h_out, h01);
                v_bf16_st_tnsr((int5){d,       t_start + 1, 0, 0, 0}, h_out, h10);
                v_bf16_st_tnsr((int5){d + 128, t_start + 1, 0, 0, 0}, h_out, h11);
                if (write_tap) {
                    v_bf16_st_tnsr((int5){tap_col + d,       t_start + 0, 0, 0, 0}, tap_out, h00);
                    v_bf16_st_tnsr((int5){tap_col + d + 128, t_start + 0, 0, 0, 0}, tap_out, h01);
                    v_bf16_st_tnsr((int5){tap_col + d,       t_start + 1, 0, 0, 0}, tap_out, h10);
                    v_bf16_st_tnsr((int5){tap_col + d + 128, t_start + 1, 0, 0, 0}, tap_out, h11);
                }
                s00 = v_bf16_mac_acc32_b(h00, h00, s00, 0); s01 = v_bf16_mac_acc32_b(h01, h01, s01, 0);
                s10 = v_bf16_mac_acc32_b(h10, h10, s10, 0); s11 = v_bf16_mac_acc32_b(h11, h11, s11, 0);
                const bfloat128 z00 = h00 * n0, z01 = h01 * n1, z10 = h10 * n0, z11 = h11 * n1;
                m15_pan_buf[g + 0] = z00;      m15_pan_buf[g + 1] = z01;
                m15_pan_buf[52 + g + 0] = z10; m15_pan_buf[52 + g + 1] = z11;
                mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(z00), v_bf16_abs_b(z01)));
                mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(z10), v_bf16_abs_b(z11)));
            }
            const float64 j0 = m5_rsqrt64(m5_r_sum64((s00.v1 + s00.v2) + (s01.v1 + s01.v2)) * inv_h + rms_eps);
            const float64 j1 = m5_rsqrt64(m5_r_sum64((s10.v1 + s10.v2) + (s11.v1 + s11.v2)) * inv_h + rms_eps);
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(mx0), f1 = v_convert_bf16_to_f32_all_b(mx1);
            const float64 sc0 = (m5_r_max64(v_f32_max_b(f0.v1, f0.v2)) * j0 + 1.0e-8f) * (1.0f / 240.0f);
            const float64 sc1 = (m5_r_max64(v_f32_max_b(f1.v1, f1.v2)) * j1 + 1.0e-8f) * (1.0f / 240.0f);
            const float64 q0 = j0 * m15_recip_fast64(sc0), q1 = j1 * m15_recip_fast64(sc1);
            const bfloat128 qb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){q0, q0});
            const bfloat128 qb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){q1, q1});
            v_f32_st_tnsr((int5){0, t_start + 0, 0, 0, 0}, x_sc, sc0);
            v_f32_st_tnsr((int5){0, t_start + 1, 0, 0, 0}, x_sc, sc1);
            #pragma loop_unroll(1)
            for (int g = 0; g < 52; g += 2) {
                v_f8_st_tnsr((int5){g << 7, t_start + 0, 0, 0, 0}, x_f8, m15_pan_pack_f8_2(m15_pan_buf[g] * qb0, m15_pan_buf[g + 1] * qb0));
                v_f8_st_tnsr((int5){g << 7, t_start + 1, 0, 0, 0}, x_f8, m15_pan_pack_f8_2(m15_pan_buf[52 + g] * qb1, m15_pan_buf[52 + g + 1] * qb1));
            }
        }
    }
    for (int t = t_start; t < end[0]; ++t) {
        float128 ssq2_0 = {0}, ssq2_1 = {0};
        float64 ssq2_0_acc = (float64)0.0f;
        float128 ssq2_2 = {0}, ssq2_3 = {0};
        bfloat128 mx_f0 = 0, mx_f1 = 0;
        if (skip_prev) {
            #pragma loop_unroll(1)
            for (int g = 0; g < bulk; g += 4) {
                const int d = g << 7;
                const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, prev_h, SW_L0CS);
                m15_pan_buf[g + 0] = h0; m15_pan_buf[g + 1] = h1;
                m15_pan_buf[g + 2] = h2; m15_pan_buf[g + 3] = h3;
                if (write_tap) {
                    v_bf16_st_tnsr((int5){tap_col + d, t, 0, 0, 0}, tap_out, h0);
                    v_bf16_st_tnsr((int5){tap_col + d + 128, t, 0, 0, 0}, tap_out, h1);
                    v_bf16_st_tnsr((int5){tap_col + d + 256, t, 0, 0, 0}, tap_out, h2);
                    v_bf16_st_tnsr((int5){tap_col + d + 384, t, 0, 0, 0}, tap_out, h3);
                }
                ssq2_0 = v_bf16_mac_acc32_b(h0, h0, ssq2_0, 0);
                ssq2_1 = v_bf16_mac_acc32_b(h1, h1, ssq2_1, 0);
                ssq2_2 = v_bf16_mac_acc32_b(h2, h2, ssq2_2, 0);
                ssq2_3 = v_bf16_mac_acc32_b(h3, h3, ssq2_3, 0);
            }
            for (int g = bulk; g < n128; ++g) {
                const int d = g << 7;
                const bfloat128 hb = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, prev_h, SW_L0CS);
                m15_pan_buf[g] = hb;
                if (write_tap) v_bf16_st_tnsr((int5){tap_col + d, t, 0, 0, 0}, tap_out, hb);
                ssq2_0 = v_bf16_mac_acc32_b(hb, hb, ssq2_0, 0);
            }
        } else {
            bfloat128 xsb = (bfloat128)0;
            if (use_fp8) {
                const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, prev_xsc);
                xsb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf});
            }
            float128 ssq1_0 = {0}, ssq1_1 = {0}, ssq1_2 = {0}, ssq1_3 = {0};
            #pragma loop_unroll(1)
            for (int g = 0; g < bulk; g += 4) {
                const int d = g << 7;
                const bfloat128 r0 = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, raw, SW_L0CS);
                const bfloat128 r1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, raw, SW_L0CS);
                const bfloat128 r2 = v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, raw, SW_L0CS);
                const bfloat128 r3 = v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, raw, SW_L0CS);
                bfloat128 y0 = r0, y1 = r1, y2 = r2, y3 = r3;
                if (use_fp8) {
                    y0 = (r0 * xsb) * m15_pan_wsc[g + 0];
                    y1 = (r1 * xsb) * m15_pan_wsc[g + 1];
                    y2 = (r2 * xsb) * m15_pan_wsc[g + 2];
                    y3 = (r3 * xsb) * m15_pan_wsc[g + 3];
                }
                m15_pan_buf[g + 0] = y0; m15_pan_buf[g + 1] = y1;
                m15_pan_buf[g + 2] = y2; m15_pan_buf[g + 3] = y3;
                ssq1_0 = v_bf16_mac_acc32_b(y0, y0, ssq1_0, 0);
                ssq1_1 = v_bf16_mac_acc32_b(y1, y1, ssq1_1, 0);
                ssq1_2 = v_bf16_mac_acc32_b(y2, y2, ssq1_2, 0);
                ssq1_3 = v_bf16_mac_acc32_b(y3, y3, ssq1_3, 0);
            }
            for (int g = bulk; g < n128; ++g) {
                const int d = g << 7;
                bfloat128 yb = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, raw, SW_L0CS);
                if (use_fp8) yb = (yb * xsb) * m15_pan_wsc[g];
                m15_pan_buf[g] = yb;
                ssq1_0 = v_bf16_mac_acc32_b(yb, yb, ssq1_0, 0);
            }
            ssq1_0.v1 += ssq1_2.v1; ssq1_0.v2 += ssq1_2.v2;
            ssq1_1.v1 += ssq1_3.v1; ssq1_1.v2 += ssq1_3.v2;
            const float64 ssq1 = (ssq1_0.v1 + ssq1_0.v2) + (ssq1_1.v1 + ssq1_1.v2);
            const float64 inv_post = m5_rsqrt64(m5_r_sum64(ssq1) * ink_srecip((float)H) + post_eps);
            const float64_pair_t ipost = {inv_post, inv_post};
            const bfloat128 inv_post_b = v_convert_f32_to_bf16_all_b(ipost);

            #pragma loop_unroll(1)
            for (int g = 0; g < bulk; g += 4) {
                const int d = g << 7;
                const bfloat128 ph0 = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 ph1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 ph2 = v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 ph3 = v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 h0 = ph0 + ((m15_pan_buf[g + 0] * inv_post_b) * m15_pan_pw1[g + 0]);
                const bfloat128 h1 = ph1 + ((m15_pan_buf[g + 1] * inv_post_b) * m15_pan_pw1[g + 1]);
                const bfloat128 h2 = ph2 + ((m15_pan_buf[g + 2] * inv_post_b) * m15_pan_pw1[g + 2]);
                const bfloat128 h3 = ph3 + ((m15_pan_buf[g + 3] * inv_post_b) * m15_pan_pw1[g + 3]);
                v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, h_out, h0);
                v_bf16_st_tnsr((int5){d + 128, t, 0, 0, 0}, h_out, h1);
                v_bf16_st_tnsr((int5){d + 256, t, 0, 0, 0}, h_out, h2);
                v_bf16_st_tnsr((int5){d + 384, t, 0, 0, 0}, h_out, h3);
                if (write_tap) {
                    v_bf16_st_tnsr((int5){tap_col + d, t, 0, 0, 0}, tap_out, h0);
                    v_bf16_st_tnsr((int5){tap_col + d + 128, t, 0, 0, 0}, tap_out, h1);
                    v_bf16_st_tnsr((int5){tap_col + d + 256, t, 0, 0, 0}, tap_out, h2);
                    v_bf16_st_tnsr((int5){tap_col + d + 384, t, 0, 0, 0}, tap_out, h3);
                }
                if (need_next) {
                    ssq2_0 = v_bf16_mac_acc32_b(h0, h0, ssq2_0, 0);
                    ssq2_1 = v_bf16_mac_acc32_b(h1, h1, ssq2_1, 0);
                    ssq2_2 = v_bf16_mac_acc32_b(h2, h2, ssq2_2, 0);
                    ssq2_3 = v_bf16_mac_acc32_b(h3, h3, ssq2_3, 0);
                    const bfloat128 y0 = h0 * m15_pan_nw[g + 0];
                    const bfloat128 y1 = h1 * m15_pan_nw[g + 1];
                    const bfloat128 y2 = h2 * m15_pan_nw[g + 2];
                    const bfloat128 y3 = h3 * m15_pan_nw[g + 3];
                    m15_pan_buf[g + 0] = y0; m15_pan_buf[g + 1] = y1;
                    m15_pan_buf[g + 2] = y2; m15_pan_buf[g + 3] = y3;
                    if (!emit_bf16 && emit_q8) {
                        mx_f0 = v_bf16_max_b(mx_f0, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
                        mx_f1 = v_bf16_max_b(mx_f1, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
                    }
                }
            }
            for (int g = bulk; g < n128; ++g) {
                const int d = g << 7;
                const bfloat128 ph = v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, prev_h, SW_L0CS);
                const bfloat128 hb = ph + ((m15_pan_buf[g] * inv_post_b) * m15_pan_pw1[g]);
                v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, h_out, hb);
                if (write_tap) v_bf16_st_tnsr((int5){tap_col + d, t, 0, 0, 0}, tap_out, hb);
                if (need_next) {
                    ssq2_0 = v_bf16_mac_acc32_b(hb, hb, ssq2_0, 0);
                    const bfloat128 yb = hb * m15_pan_nw[g];
                    m15_pan_buf[g] = yb;
                    if (!emit_bf16 && emit_q8) mx_f0 = v_bf16_max_b(mx_f0, v_bf16_abs_b(yb));
                }
            }
        }
        if (!need_next) continue;
        (void)ssq2_0_acc;
        ssq2_0.v1 += ssq2_2.v1; ssq2_0.v2 += ssq2_2.v2;
        ssq2_1.v1 += ssq2_3.v1; ssq2_1.v2 += ssq2_3.v2;
        const float64 ssq2 = (ssq2_0.v1 + ssq2_0.v2) + (ssq2_1.v1 + ssq2_1.v2);
        const float64 inv_next = m5_rsqrt64(m5_r_sum64(ssq2) * ink_srecip((float)H) + rms_eps);
        if (!emit_bf16 && emit_q8 && !skip_prev) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx_f0, mx_f1));
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) * inv_next + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = inv_next * m15_recip_fast64(sc_v);
            const bfloat128 qib = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, x_sc, sc_v);
            const int pairs = n128 & ~1;
            const int pbulk = pairs & ~3;
            #pragma loop_unroll(1)
            for (int g = 0; g < pbulk; g += 4) {
                const minifloat256 q0 = m15_pan_pack_f8_2(m15_pan_buf[g + 0] * qib, m15_pan_buf[g + 1] * qib);
                const minifloat256 q1 = m15_pan_pack_f8_2(m15_pan_buf[g + 2] * qib, m15_pan_buf[g + 3] * qib);
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_f8, q0);
                v_f8_st_tnsr((int5){(g + 2) << 7, t, 0, 0, 0}, x_f8, q1);
            }
            for (int g = pbulk; g < pairs; g += 2) {
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_f8,
                             m15_pan_pack_f8_2(m15_pan_buf[g + 0] * qib, m15_pan_buf[g + 1] * qib));
            }
            continue;
        }
        const float64_pair_t invp = {inv_next, inv_next};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        bfloat128 mx0 = 0, mx1 = 0;
        #pragma loop_unroll(1)
        for (int g = 0; g < bulk; g += 4) {
            const int d = g << 7;
            const bfloat128 y0 = skip_prev ? ((m15_pan_buf[g + 0] * inv_b) * m15_pan_nw[g + 0]) : (m15_pan_buf[g + 0] * inv_b);
            const bfloat128 y1 = skip_prev ? ((m15_pan_buf[g + 1] * inv_b) * m15_pan_nw[g + 1]) : (m15_pan_buf[g + 1] * inv_b);
            const bfloat128 y2 = skip_prev ? ((m15_pan_buf[g + 2] * inv_b) * m15_pan_nw[g + 2]) : (m15_pan_buf[g + 2] * inv_b);
            const bfloat128 y3 = skip_prev ? ((m15_pan_buf[g + 3] * inv_b) * m15_pan_nw[g + 3]) : (m15_pan_buf[g + 3] * inv_b);
            if (emit_bf16) {
                v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, x_bf16, y0);
                v_bf16_st_tnsr((int5){d + 128, t, 0, 0, 0}, x_bf16, y1);
                v_bf16_st_tnsr((int5){d + 256, t, 0, 0, 0}, x_bf16, y2);
                v_bf16_st_tnsr((int5){d + 384, t, 0, 0, 0}, x_bf16, y3);
            }
            if (emit_q8) {
                m15_pan_buf[g + 0] = y0; m15_pan_buf[g + 1] = y1;
                m15_pan_buf[g + 2] = y2; m15_pan_buf[g + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
                mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
            }
        }
        for (int g = bulk; g < n128; ++g) {
            const bfloat128 yb = skip_prev ? ((m15_pan_buf[g] * inv_b) * m15_pan_nw[g]) : (m15_pan_buf[g] * inv_b);
            if (emit_bf16) v_bf16_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_bf16, yb);
            if (emit_q8) {
                m15_pan_buf[g] = yb;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
            }
        }
        if (emit_q8) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m15_recip_fast64(sc_v);
            const float64_pair_t sp = {inv_s, inv_s};
            const bfloat128 qib = v_convert_f32_to_bf16_all_b(sp);
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, x_sc, sc_v);
            const int pairs = n128 & ~1;
            const int pbulk = pairs & ~3;
            #pragma loop_unroll(1)
            for (int g = 0; g < pbulk; g += 4) {
                const minifloat256 q0 = m15_pan_pack_f8_2(m15_pan_buf[g + 0] * qib, m15_pan_buf[g + 1] * qib);
                const minifloat256 q1 = m15_pan_pack_f8_2(m15_pan_buf[g + 2] * qib, m15_pan_buf[g + 3] * qib);
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_f8, q0);
                v_f8_st_tnsr((int5){(g + 2) << 7, t, 0, 0, 0}, x_f8, q1);
            }
            for (int g = pbulk; g < pairs; g += 2) {
                const minifloat256 q0 = m15_pan_pack_f8_2(m15_pan_buf[g + 0] * qib, m15_pan_buf[g + 1] * qib);
                v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_f8, q0);
            }
        }
    }
}
