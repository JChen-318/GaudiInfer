// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill 24-TPC SRAM-Resident Chunk-16 WY-GDP State Loop Kernel (4x-unrolled MLP!).
// Modes:
//   0 = init:  s_sram = ssm_hbm; sb_sram = bf16(ssm_hbm)
//   1 = delta: del_sram = bf16(u0_sram - ws_sram); if (t_out >= 0) write y_f32[t_out..t_out+15] = bf16(oi + oin)
//   2 = upd:   s_sram = s_sram * gl_sram[gl_off + h] + ds_sram; sb_sram = bf16(s_sram)
//   3 = fini:  if (t_out >= 0) write y_f32[t_out..t_out+15] = bf16(oi + oin); if (flush_ssm) ssm_hbm = s_sram
#include "m5_math_gaudi2.h"

void main(tensor ssm_hbm, tensor s_sram, tensor sb_sram, tensor gl_sram, tensor ds_sram,
          tensor u0_sram, tensor ws_sram, tensor del_sram,
          tensor oi_sram, tensor oin_sram, tensor y_f32,
          int mode, int t_out, int gl_off, int flush_ssm)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int h = start[0]; h < end[0]; ++h) {
        const int r64_rot = (h & 15) << 2;
        const int r32_rot = (h & 7) << 2;
        const int r8_rot  = (h & 3) << 1;
        if (mode == 0) {
            #pragma loop_unroll(1)
            for (int ri = 0; ri < 64; ri += 4) {
                const int r = (ri + r64_rot) & 63;
                int5 c0a = {0, r,     h, 0, 0}, c0b = {64, r,     h, 0, 0};
                int5 c1a = {0, r + 1, h, 0, 0}, c1b = {64, r + 1, h, 0, 0};
                int5 c2a = {0, r + 2, h, 0, 0}, c2b = {64, r + 2, h, 0, 0};
                int5 c3a = {0, r + 3, h, 0, 0}, c3b = {64, r + 3, h, 0, 0};
                const float64 s0a = v_f32_ld_tnsr_b(c0a, ssm_hbm, SW_L0CS), s0b = v_f32_ld_tnsr_b(c0b, ssm_hbm, SW_L0CS);
                const float64 s1a = v_f32_ld_tnsr_b(c1a, ssm_hbm, SW_L0CS), s1b = v_f32_ld_tnsr_b(c1b, ssm_hbm, SW_L0CS);
                const float64 s2a = v_f32_ld_tnsr_b(c2a, ssm_hbm, SW_L0CS), s2b = v_f32_ld_tnsr_b(c2b, ssm_hbm, SW_L0CS);
                const float64 s3a = v_f32_ld_tnsr_b(c3a, ssm_hbm, SW_L0CS), s3b = v_f32_ld_tnsr_b(c3b, ssm_hbm, SW_L0CS);
                v_f32_st_tnsr(c0a, s_sram, s0a); v_f32_st_tnsr(c0b, s_sram, s0b);
                v_f32_st_tnsr(c1a, s_sram, s1a); v_f32_st_tnsr(c1b, s_sram, s1b);
                v_f32_st_tnsr(c2a, s_sram, s2a); v_f32_st_tnsr(c2b, s_sram, s2b);
                v_f32_st_tnsr(c3a, s_sram, s3a); v_f32_st_tnsr(c3b, s_sram, s3b);
                v_bf16_st_tnsr(c0a, sb_sram, m5_f32_pair_to_bf16_linear(s0a, s0b));
                v_bf16_st_tnsr(c1a, sb_sram, m5_f32_pair_to_bf16_linear(s1a, s1b));
                v_bf16_st_tnsr(c2a, sb_sram, m5_f32_pair_to_bf16_linear(s2a, s2b));
                v_bf16_st_tnsr(c3a, sb_sram, m5_f32_pair_to_bf16_linear(s3a, s3b));
            }
        } else if (mode == 1) {
            #pragma loop_unroll(1)
            for (int ri = 0; ri < 32; ri += 4) {
                const int r = (ri + r32_rot) & 31;
                int5 c0 = {0, r,     h, 0, 0}, c1 = {0, r + 1, h, 0, 0};
                int5 c2 = {0, r + 2, h, 0, 0}, c3 = {0, r + 3, h, 0, 0};
                const bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u0_sram, SW_L0CS), w0 = v_bf16_ld_tnsr_b(c0, ws_sram, SW_L0CS);
                const bfloat128 u1 = v_bf16_ld_tnsr_b(c1, u0_sram, SW_L0CS), w1 = v_bf16_ld_tnsr_b(c1, ws_sram, SW_L0CS);
                const bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u0_sram, SW_L0CS), w2 = v_bf16_ld_tnsr_b(c2, ws_sram, SW_L0CS);
                const bfloat128 u3 = v_bf16_ld_tnsr_b(c3, u0_sram, SW_L0CS), w3 = v_bf16_ld_tnsr_b(c3, ws_sram, SW_L0CS);
                const float64_pair_t fu0 = v_convert_bf16_to_f32_all_b(u0), fw0 = v_convert_bf16_to_f32_all_b(w0);
                const float64_pair_t fu1 = v_convert_bf16_to_f32_all_b(u1), fw1 = v_convert_bf16_to_f32_all_b(w1);
                const float64_pair_t fu2 = v_convert_bf16_to_f32_all_b(u2), fw2 = v_convert_bf16_to_f32_all_b(w2);
                const float64_pair_t fu3 = v_convert_bf16_to_f32_all_b(u3), fw3 = v_convert_bf16_to_f32_all_b(w3);
                float64_pair_t d0, d1, d2, d3;
                d0.v1 = fu0.v1 - fw0.v1; d0.v2 = fu0.v2 - fw0.v2;
                d1.v1 = fu1.v1 - fw1.v1; d1.v2 = fu1.v2 - fw1.v2;
                d2.v1 = fu2.v1 - fw2.v1; d2.v2 = fu2.v2 - fw2.v2;
                d3.v1 = fu3.v1 - fw3.v1; d3.v2 = fu3.v2 - fw3.v2;
                v_bf16_st_tnsr(c0, del_sram, v_convert_f32_to_bf16_all_b(d0));
                v_bf16_st_tnsr(c1, del_sram, v_convert_f32_to_bf16_all_b(d1));
                v_bf16_st_tnsr(c2, del_sram, v_convert_f32_to_bf16_all_b(d2));
                v_bf16_st_tnsr(c3, del_sram, v_convert_f32_to_bf16_all_b(d3));
            }
            if (t_out >= 0) {
                #pragma loop_unroll(1)
                for (int ri = 0; ri < 8; ri += 2) {
                    const int r = (ri + r8_rot) & 7;
                    int5 o0 = {0, r, h, 0, 0}, o1 = {0, r + 1, h, 0, 0};
                    const bfloat128 a0 = v_bf16_ld_tnsr_b(o0, oi_sram, SW_L0CS), b0 = v_bf16_ld_tnsr_b(o0, oin_sram, SW_L0CS);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b(o1, oi_sram, SW_L0CS), b1 = v_bf16_ld_tnsr_b(o1, oin_sram, SW_L0CS);
                    const float64_pair_t fa0 = m5_bf16_to_f32_linear(a0), fb0 = m5_bf16_to_f32_linear(b0);
                    const float64_pair_t fa1 = m5_bf16_to_f32_linear(a1), fb1 = m5_bf16_to_f32_linear(b1);
                    int5 y0 = {0, h, t_out + (r << 1),     0, 0}, y1 = {0, h, t_out + (r << 1) + 1, 0, 0};
                    int5 y2 = {0, h, t_out + (r << 1) + 2, 0, 0}, y3 = {0, h, t_out + (r << 1) + 3, 0, 0};
                    v_f32_st_tnsr(y0, y_f32, m5_bf16_round(fa0.v1 + fb0.v1));
                    v_f32_st_tnsr(y1, y_f32, m5_bf16_round(fa0.v2 + fb0.v2));
                    v_f32_st_tnsr(y2, y_f32, m5_bf16_round(fa1.v1 + fb1.v1));
                    v_f32_st_tnsr(y3, y_f32, m5_bf16_round(fa1.v2 + fb1.v2));
                }
            }
        } else if (mode == 2) {
            int5 gc = {gl_off + h, 0, 0, 0, 0};
            const float64 vgl = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, gl_sram), SW_L0CD);
            #pragma loop_unroll(1)
            for (int ri = 0; ri < 64; ri += 2) {
                const int r = (ri + r64_rot) & 63;
                int5 c0a = {0, r,     h, 0, 0}, c0b = {64, r,     h, 0, 0};
                int5 c1a = {0, r + 1, h, 0, 0}, c1b = {64, r + 1, h, 0, 0};
                const float64 l0a = v_f32_ld_tnsr_b(c0a, s_sram, SW_L0CS), d0a = v_f32_ld_tnsr_b(c0a, ds_sram, SW_L0CS);
                const float64 l0b = v_f32_ld_tnsr_b(c0b, s_sram, SW_L0CS), d0b = v_f32_ld_tnsr_b(c0b, ds_sram, SW_L0CS);
                const float64 l1a = v_f32_ld_tnsr_b(c1a, s_sram, SW_L0CS), d1a = v_f32_ld_tnsr_b(c1a, ds_sram, SW_L0CS);
                const float64 l1b = v_f32_ld_tnsr_b(c1b, s_sram, SW_L0CS), d1b = v_f32_ld_tnsr_b(c1b, ds_sram, SW_L0CS);
                const float64 s0a = v_f32_mac_b(l0a, vgl, d0a);
                const float64 s0b = v_f32_mac_b(l0b, vgl, d0b);
                const float64 s1a = v_f32_mac_b(l1a, vgl, d1a);
                const float64 s1b = v_f32_mac_b(l1b, vgl, d1b);
                v_f32_st_tnsr(c0a, s_sram, s0a); v_f32_st_tnsr(c0b, s_sram, s0b);
                v_f32_st_tnsr(c1a, s_sram, s1a); v_f32_st_tnsr(c1b, s_sram, s1b);
                v_bf16_st_tnsr(c0a, sb_sram, m5_f32_pair_to_bf16_linear(s0a, s0b));
                v_bf16_st_tnsr(c1a, sb_sram, m5_f32_pair_to_bf16_linear(s1a, s1b));
            }
        } else {
            if (t_out >= 0) {
                #pragma loop_unroll(1)
                for (int ri = 0; ri < 8; ri += 2) {
                    const int r = (ri + r8_rot) & 7;
                    int5 o0 = {0, r, h, 0, 0}, o1 = {0, r + 1, h, 0, 0};
                    const bfloat128 a0 = v_bf16_ld_tnsr_b(o0, oi_sram, SW_L0CS), b0 = v_bf16_ld_tnsr_b(o0, oin_sram, SW_L0CS);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b(o1, oi_sram, SW_L0CS), b1 = v_bf16_ld_tnsr_b(o1, oin_sram, SW_L0CS);
                    const float64_pair_t fa0 = m5_bf16_to_f32_linear(a0), fb0 = m5_bf16_to_f32_linear(b0);
                    const float64_pair_t fa1 = m5_bf16_to_f32_linear(a1), fb1 = m5_bf16_to_f32_linear(b1);
                    int5 y0 = {0, h, t_out + (r << 1),     0, 0}, y1 = {0, h, t_out + (r << 1) + 1, 0, 0};
                    int5 y2 = {0, h, t_out + (r << 1) + 2, 0, 0}, y3 = {0, h, t_out + (r << 1) + 3, 0, 0};
                    v_f32_st_tnsr(y0, y_f32, m5_bf16_round(fa0.v1 + fb0.v1));
                    v_f32_st_tnsr(y1, y_f32, m5_bf16_round(fa0.v2 + fb0.v2));
                    v_f32_st_tnsr(y2, y_f32, m5_bf16_round(fa1.v1 + fb1.v1));
                    v_f32_st_tnsr(y3, y_f32, m5_bf16_round(fa1.v2 + fb1.v2));
                }
            }
            if (flush_ssm) {
                #pragma loop_unroll(1)
                for (int ri = 0; ri < 64; ri += 4) {
                    const int r = (ri + r64_rot) & 63;
                    int5 c0a = {0, r,     h, 0, 0}, c0b = {64, r,     h, 0, 0};
                    int5 c1a = {0, r + 1, h, 0, 0}, c1b = {64, r + 1, h, 0, 0};
                    int5 c2a = {0, r + 2, h, 0, 0}, c2b = {64, r + 2, h, 0, 0};
                    int5 c3a = {0, r + 3, h, 0, 0}, c3b = {64, r + 3, h, 0, 0};
                    const float64 s0a = v_f32_ld_tnsr_b(c0a, s_sram, SW_L0CS), s0b = v_f32_ld_tnsr_b(c0b, s_sram, SW_L0CS);
                    const float64 s1a = v_f32_ld_tnsr_b(c1a, s_sram, SW_L0CS), s1b = v_f32_ld_tnsr_b(c1b, s_sram, SW_L0CS);
                    const float64 s2a = v_f32_ld_tnsr_b(c2a, s_sram, SW_L0CS), s2b = v_f32_ld_tnsr_b(c2b, s_sram, SW_L0CS);
                    const float64 s3a = v_f32_ld_tnsr_b(c3a, s_sram, SW_L0CS), s3b = v_f32_ld_tnsr_b(c3b, s_sram, SW_L0CS);
                    v_f32_st_tnsr(c0a, ssm_hbm, s0a); v_f32_st_tnsr(c0b, ssm_hbm, s0b);
                    v_f32_st_tnsr(c1a, ssm_hbm, s1a); v_f32_st_tnsr(c1b, ssm_hbm, s1b);
                    v_f32_st_tnsr(c2a, ssm_hbm, s2a); v_f32_st_tnsr(c2b, ssm_hbm, s2b);
                    v_f32_st_tnsr(c3a, ssm_hbm, s3a); v_f32_st_tnsr(c3b, ssm_hbm, s3b);
                }
            }
        }
    }
}
