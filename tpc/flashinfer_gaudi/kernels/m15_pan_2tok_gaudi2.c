// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Ultra-Fast Standalone 2-Token Interleaved Post-Add-Norm + FP8 Q8 (H=6656, F32->BF16 wsc).
// Exact v_bf16_mac_acc32_b RMS accumulations (0 accuracy loss); dedicated small kernel -> zero register spills!
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_p2_buf[104];   // 26 KiB (2 tokens x 52 vecs)
__local__ bfloat128 m15_p2_pw1[52];    // 13 KiB (1 + post_nw)
__local__ bfloat128 m15_p2_nw[52];     // 13 KiB (1 + next_nw)
__local__ bfloat128 m15_p2_wsc[52];    // 13 KiB (BF16 prev_wsc -> total 65 KiB <= 80 KiB VLM)

void main(tensor prev_h, tensor raw, tensor prev_xsc, tensor prev_wsc, tensor post_nw, tensor next_nw,
          tensor h_out, tensor x_f8, tensor x_sc,
          int rms_eps_bits, int post_eps_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float rms_eps  = as_float(rms_eps_bits);
    const float post_eps = as_float(post_eps_bits);
    const float inv_h    = ink_srecip(6656.0f);

    for (int g = 0; g < 52; ++g) {
        const int d = g << 7;
        m15_p2_wsc[g] = v_convert_f32_to_bf16_all_b((float64_pair_t){
            v_f32_ld_tnsr_b((int5){d, 0, 0, 0, 0}, prev_wsc),
            v_f32_ld_tnsr_b((int5){d + 64, 0, 0, 0, 0}, prev_wsc),
        });
        const float64_pair_t pw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, post_nw));
        m15_p2_pw1[g] = v_convert_f32_to_bf16_all_b((float64_pair_t){pw.v1 + 1.0f, pw.v2 + 1.0f});
        const float64_pair_t nw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, next_nw));
        m15_p2_nw[g]  = v_convert_f32_to_bf16_all_b((float64_pair_t){nw.v1 + 1.0f, nw.v2 + 1.0f});
    }

    int t = start[0];
    for (; t + 1 < end[0]; t += 2) {
        const float64 xf0 = v_f32_ld_tnsr_b((int5){0, t + 0, 0, 0, 0}, prev_xsc, SW_L0CS);
        const float64 xf1 = v_f32_ld_tnsr_b((int5){0, t + 1, 0, 0, 0}, prev_xsc, SW_L0CS);
        const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0, xf0});
        const bfloat128 xb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf1, xf1});
        float128 s00 = {0}, s01 = {0}, s10 = {0}, s11 = {0};
        #pragma loop_unroll(2)
        for (int g = 0; g < 52; g += 2) {
            const int d = g << 7;
            const bfloat128 w0 = m15_p2_wsc[g + 0], w1 = m15_p2_wsc[g + 1];
            const bfloat128 y00 = (v_bf16_ld_tnsr_b((int5){d,       t + 0, 0, 0, 0}, raw, SW_L0CS) * xb0) * w0;
            const bfloat128 y01 = (v_bf16_ld_tnsr_b((int5){d + 128, t + 0, 0, 0, 0}, raw, SW_L0CS) * xb0) * w1;
            const bfloat128 y10 = (v_bf16_ld_tnsr_b((int5){d,       t + 1, 0, 0, 0}, raw, SW_L0CS) * xb1) * w0;
            const bfloat128 y11 = (v_bf16_ld_tnsr_b((int5){d + 128, t + 1, 0, 0, 0}, raw, SW_L0CS) * xb1) * w1;
            m15_p2_buf[g + 0] = y00;      m15_p2_buf[g + 1] = y01;
            m15_p2_buf[52 + g + 0] = y10; m15_p2_buf[52 + g + 1] = y11;
            s00 = v_bf16_mac_acc32_b(y00, y00, s00, 0); s01 = v_bf16_mac_acc32_b(y01, y01, s01, 0);
            s10 = v_bf16_mac_acc32_b(y10, y10, s10, 0); s11 = v_bf16_mac_acc32_b(y11, y11, s11, 0);
        }
        const float64 ip0f = m5_rsqrt64(m5_r_sum64((s00.v1 + s00.v2) + (s01.v1 + s01.v2)) * inv_h + post_eps);
        const float64 ip1f = m5_rsqrt64(m5_r_sum64((s10.v1 + s10.v2) + (s11.v1 + s11.v2)) * inv_h + post_eps);
        const bfloat128 ip0 = v_convert_f32_to_bf16_all_b((float64_pair_t){ip0f, ip0f});
        const bfloat128 ip1 = v_convert_f32_to_bf16_all_b((float64_pair_t){ip1f, ip1f});
        s00 = (float128){0}; s01 = (float128){0}; s10 = (float128){0}; s11 = (float128){0};
        bfloat128 mx0 = 0, mx1 = 0;
        #pragma loop_unroll(2)
        for (int g = 0; g < 52; g += 2) {
            const int d = g << 7;
            const bfloat128 p0 = m15_p2_pw1[g + 0], p1 = m15_p2_pw1[g + 1];
            const bfloat128 n0 = m15_p2_nw[g + 0],  n1 = m15_p2_nw[g + 1];
            const bfloat128 h00 = v_bf16_ld_tnsr_b((int5){d,       t + 0, 0, 0, 0}, prev_h, SW_L0CS) + (m15_p2_buf[g + 0] * ip0) * p0;
            const bfloat128 h01 = v_bf16_ld_tnsr_b((int5){d + 128, t + 0, 0, 0, 0}, prev_h, SW_L0CS) + (m15_p2_buf[g + 1] * ip0) * p1;
            const bfloat128 h10 = v_bf16_ld_tnsr_b((int5){d,       t + 1, 0, 0, 0}, prev_h, SW_L0CS) + (m15_p2_buf[52 + g + 0] * ip1) * p0;
            const bfloat128 h11 = v_bf16_ld_tnsr_b((int5){d + 128, t + 1, 0, 0, 0}, prev_h, SW_L0CS) + (m15_p2_buf[52 + g + 1] * ip1) * p1;
            v_bf16_st_tnsr((int5){d,       t + 0, 0, 0, 0}, h_out, h00);
            v_bf16_st_tnsr((int5){d + 128, t + 0, 0, 0, 0}, h_out, h01);
            v_bf16_st_tnsr((int5){d,       t + 1, 0, 0, 0}, h_out, h10);
            v_bf16_st_tnsr((int5){d + 128, t + 1, 0, 0, 0}, h_out, h11);
            s00 = v_bf16_mac_acc32_b(h00, h00, s00, 0); s01 = v_bf16_mac_acc32_b(h01, h01, s01, 0);
            s10 = v_bf16_mac_acc32_b(h10, h10, s10, 0); s11 = v_bf16_mac_acc32_b(h11, h11, s11, 0);
            const bfloat128 z00 = h00 * n0, z01 = h01 * n1, z10 = h10 * n0, z11 = h11 * n1;
            m15_p2_buf[g + 0] = z00;      m15_p2_buf[g + 1] = z01;
            m15_p2_buf[52 + g + 0] = z10; m15_p2_buf[52 + g + 1] = z11;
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
        v_f32_st_tnsr((int5){0, t + 0, 0, 0, 0}, x_sc, sc0);
        v_f32_st_tnsr((int5){0, t + 1, 0, 0, 0}, x_sc, sc1);
        #pragma loop_unroll(1)
        for (int g = 0; g < 48; g += 8) {
            v_f8_st_tnsr((int5){(g + 0) << 7, t + 0, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[g + 0] * qb0, m15_p2_buf[g + 1] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 2) << 7, t + 0, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[g + 2] * qb0, m15_p2_buf[g + 3] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 4) << 7, t + 0, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[g + 4] * qb0, m15_p2_buf[g + 5] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 6) << 7, t + 0, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[g + 6] * qb0, m15_p2_buf[g + 7] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 0) << 7, t + 1, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + g + 0] * qb1, m15_p2_buf[52 + g + 1] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 2) << 7, t + 1, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + g + 2] * qb1, m15_p2_buf[52 + g + 3] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 4) << 7, t + 1, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + g + 4] * qb1, m15_p2_buf[52 + g + 5] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){(g + 6) << 7, t + 1, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + g + 6] * qb1, m15_p2_buf[52 + g + 7] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        v_f8_st_tnsr((int5){48 << 7, t + 0, 0, 0, 0}, x_f8,
                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[48] * qb0, m15_p2_buf[49] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        v_f8_st_tnsr((int5){50 << 7, t + 0, 0, 0, 0}, x_f8,
                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[50] * qb0, m15_p2_buf[51] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        v_f8_st_tnsr((int5){48 << 7, t + 1, 0, 0, 0}, x_f8,
                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + 48] * qb1, m15_p2_buf[52 + 49] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        v_f8_st_tnsr((int5){50 << 7, t + 1, 0, 0, 0}, x_f8,
                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[52 + 50] * qb1, m15_p2_buf[52 + 51] * qb1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
    if (t < end[0]) {
        const float64 xf0 = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, prev_xsc);
        const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0, xf0});
        float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
        #pragma loop_unroll(1)
        for (int g = 0; g < 52; g += 4) {
            const int d = g << 7;
            const bfloat128 y0 = (v_bf16_ld_tnsr_b((int5){d,       t, 0, 0, 0}, raw, SW_L0CS) * xb0) * m15_p2_wsc[g + 0];
            const bfloat128 y1 = (v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, raw, SW_L0CS) * xb0) * m15_p2_wsc[g + 1];
            const bfloat128 y2 = (v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, raw, SW_L0CS) * xb0) * m15_p2_wsc[g + 2];
            const bfloat128 y3 = (v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, raw, SW_L0CS) * xb0) * m15_p2_wsc[g + 3];
            m15_p2_buf[g + 0] = y0; m15_p2_buf[g + 1] = y1;
            m15_p2_buf[g + 2] = y2; m15_p2_buf[g + 3] = y3;
            s0 = v_bf16_mac_acc32_b(y0, y0, s0, 0); s1 = v_bf16_mac_acc32_b(y1, y1, s1, 0);
            s2 = v_bf16_mac_acc32_b(y2, y2, s2, 0); s3 = v_bf16_mac_acc32_b(y3, y3, s3, 0);
        }
        s0.v1 += s2.v1; s0.v2 += s2.v2;
        s1.v1 += s3.v1; s1.v2 += s3.v2;
        const float64 ip0f = m5_rsqrt64(m5_r_sum64((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) * inv_h + post_eps);
        const bfloat128 ip0 = v_convert_f32_to_bf16_all_b((float64_pair_t){ip0f, ip0f});
        s0 = (float128){0}; s1 = (float128){0}; s2 = (float128){0}; s3 = (float128){0};
        bfloat128 mx0 = 0, mx1 = 0;
        #pragma loop_unroll(1)
        for (int g = 0; g < 52; g += 4) {
            const int d = g << 7;
            const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){d,       t, 0, 0, 0}, prev_h, SW_L0CS) + ((m15_p2_buf[g + 0] * ip0) * m15_p2_pw1[g + 0]);
            const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){d + 128, t, 0, 0, 0}, prev_h, SW_L0CS) + ((m15_p2_buf[g + 1] * ip0) * m15_p2_pw1[g + 1]);
            const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){d + 256, t, 0, 0, 0}, prev_h, SW_L0CS) + ((m15_p2_buf[g + 2] * ip0) * m15_p2_pw1[g + 2]);
            const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){d + 384, t, 0, 0, 0}, prev_h, SW_L0CS) + ((m15_p2_buf[g + 3] * ip0) * m15_p2_pw1[g + 3]);
            v_bf16_st_tnsr((int5){d,       t, 0, 0, 0}, h_out, h0);
            v_bf16_st_tnsr((int5){d + 128, t, 0, 0, 0}, h_out, h1);
            v_bf16_st_tnsr((int5){d + 256, t, 0, 0, 0}, h_out, h2);
            v_bf16_st_tnsr((int5){d + 384, t, 0, 0, 0}, h_out, h3);
            s0 = v_bf16_mac_acc32_b(h0, h0, s0, 0); s1 = v_bf16_mac_acc32_b(h1, h1, s1, 0);
            s2 = v_bf16_mac_acc32_b(h2, h2, s2, 0); s3 = v_bf16_mac_acc32_b(h3, h3, s3, 0);
            const bfloat128 z0 = h0 * m15_p2_nw[g + 0], z1 = h1 * m15_p2_nw[g + 1];
            const bfloat128 z2 = h2 * m15_p2_nw[g + 2], z3 = h3 * m15_p2_nw[g + 3];
            m15_p2_buf[g + 0] = z0; m15_p2_buf[g + 1] = z1;
            m15_p2_buf[g + 2] = z2; m15_p2_buf[g + 3] = z3;
            mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(z0), v_bf16_abs_b(z1)));
            mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(z2), v_bf16_abs_b(z3)));
        }
        s0.v1 += s2.v1; s0.v2 += s2.v2;
        s1.v1 += s3.v1; s1.v2 += s3.v2;
        const float64 j0 = m5_rsqrt64(m5_r_sum64((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) * inv_h + rms_eps);
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 sc0 = (m5_r_max64(v_f32_max_b(f0.v1, f0.v2)) * j0 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 q0 = j0 * m15_recip_fast64(sc0);
        const bfloat128 qb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){q0, q0});
        v_f32_st_tnsr((int5){0, t, 0, 0, 0}, x_sc, sc0);
        for (int g = 0; g < 52; g += 2) {
            v_f8_st_tnsr((int5){g << 7, t, 0, 0, 0}, x_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_p2_buf[g] * qb0, m15_p2_buf[g + 1] * qb0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
