// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC Fast Speculative Snapshot Commit (32x GDP SSM + 32x GDP Conv + last_h_final).
// Replaces 65x Synapse synMemCopyAsync calls + stream_.synchronize() (~1.4 ms) with ONE 24-TPC streaming copy (~35 us)!
// Tensors (dim 0 fastest):
//   ssm_snap     f32  [128, 64, 24, 4, L]
//   ssm_dst      f32  [128, 64, 24, L]
//   conv_snap    bf16 [16896, 3, 4, L]
//   conv_dst     bf16 [16896, 3, L]
//   h_final_all  bf16 [3072, 4]
//   last_h_final bf16 [3072]
// Scalar param (SRF 0): k_idx (i32, 0..3).
// Index space: [24].
#include "m5_math_gaudi2.h"

void main(tensor ssm_snap, tensor ssm_dst, tensor conv_snap, tensor conv_dst,
          tensor h_final_all, tensor last_h_final, int k_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int L = get_dim_size(ssm_dst, 3);
    const int total_conv_rows = L * 3;
    const int conv_per = (total_conv_rows + 23) / 24;

    for (int core = start[0]; core < end[0]; ++core) {
        // 1. Copy last_h_final (24 x 128 bf16 = 3072 bf16 -> 1 vector per core)
        {
            int5 hs = {core << 7, k_idx, 0, 0, 0};
            int5 hd = {core << 7, 0, 0, 0, 0};
            v_bf16_st_tnsr(hd, last_h_final, v_bf16_ld_tnsr_b(hs, h_final_all, SW_L0CS));
        }

        // 2. Copy all L layers of GDP SSM for head h = core (24 heads = 1 head/core, 0% imbalance!)
        #pragma loop_unroll(1)
        for (int l = 0; l < L; ++l) {
            int5 s0 = {0,  0, core, k_idx, l};
            int5 s1 = {64, 0, core, k_idx, l};
            int5 s2 = {0,  1, core, k_idx, l};
            int5 s3 = {64, 1, core, k_idx, l};
            float64 a0 = v_f32_ld_tnsr_b(s0, ssm_snap, SW_L0CS);
            float64 a1 = v_f32_ld_tnsr_b(s1, ssm_snap, SW_L0CS);
            float64 a2 = v_f32_ld_tnsr_b(s2, ssm_snap, SW_L0CS);
            float64 a3 = v_f32_ld_tnsr_b(s3, ssm_snap, SW_L0CS);
            #pragma loop_unroll(1)
            for (int r = 0; r < 64; r += 2) {
                float64 n0 = a0, n1 = a1, n2 = a2, n3 = a3;
                if (r + 2 < 64) {
                    s0[1] = r + 2; s1[1] = r + 2; s2[1] = r + 3; s3[1] = r + 3;
                    n0 = v_f32_ld_tnsr_b(s0, ssm_snap, SW_L0CS);
                    n1 = v_f32_ld_tnsr_b(s1, ssm_snap, SW_L0CS);
                    n2 = v_f32_ld_tnsr_b(s2, ssm_snap, SW_L0CS);
                    n3 = v_f32_ld_tnsr_b(s3, ssm_snap, SW_L0CS);
                }
                int5 d0 = {0,  r,     core, l, 0};
                int5 d1 = {64, r,     core, l, 0};
                int5 d2 = {0,  r + 1, core, l, 0};
                int5 d3 = {64, r + 1, core, l, 0};
                v_f32_st_tnsr(d0, ssm_dst, a0);
                v_f32_st_tnsr(d1, ssm_dst, a1);
                v_f32_st_tnsr(d2, ssm_dst, a2);
                v_f32_st_tnsr(d3, ssm_dst, a3);
                a0 = n0; a1 = n1; a2 = n2; a3 = n3;
            }
        }

        // 3. Copy conv rows assigned to this core (L*3 = 96 -> 4 rows/core, 132 x 128 bf16 = 33 x 4 vectors)
        const int wi0 = core * conv_per;
        const int wi1 = (wi0 + conv_per < total_conv_rows) ? (wi0 + conv_per) : total_conv_rows;
        #pragma loop_unroll(1)
        for (int wi = wi0; wi < wi1; ++wi) {
            const int l = wi / 3;
            const int r = wi - l * 3;
            int5 c0 = {0,   r, k_idx, l, 0};
            int5 c1 = {128, r, k_idx, l, 0};
            int5 c2 = {256, r, k_idx, l, 0};
            int5 c3 = {384, r, k_idx, l, 0};
            bfloat128 b0 = v_bf16_ld_tnsr_b(c0, conv_snap, SW_L0CS);
            bfloat128 b1 = v_bf16_ld_tnsr_b(c1, conv_snap, SW_L0CS);
            bfloat128 b2 = v_bf16_ld_tnsr_b(c2, conv_snap, SW_L0CS);
            bfloat128 b3 = v_bf16_ld_tnsr_b(c3, conv_snap, SW_L0CS);
            #pragma loop_unroll(1)
            for (int d = 0; d < 16896; d += 512) {
                bfloat128 n0 = b0, n1 = b1, n2 = b2, n3 = b3;
                if (d + 512 < 16896) {
                    c0[0] = d + 512; c1[0] = d + 640; c2[0] = d + 768; c3[0] = d + 896;
                    n0 = v_bf16_ld_tnsr_b(c0, conv_snap, SW_L0CS);
                    n1 = v_bf16_ld_tnsr_b(c1, conv_snap, SW_L0CS);
                    n2 = v_bf16_ld_tnsr_b(c2, conv_snap, SW_L0CS);
                    n3 = v_bf16_ld_tnsr_b(c3, conv_snap, SW_L0CS);
                }
                int5 o0 = {d,       r, l, 0, 0};
                int5 o1 = {d + 128, r, l, 0, 0};
                int5 o2 = {d + 256, r, l, 0, 0};
                int5 o3 = {d + 384, r, l, 0, 0};
                v_bf16_st_tnsr(o0, conv_dst, b0);
                v_bf16_st_tnsr(o1, conv_dst, b1);
                v_bf16_st_tnsr(o2, conv_dst, b2);
                v_bf16_st_tnsr(o3, conv_dst, b3);
                b0 = n0; b1 = n1; b2 = n2; b3 = n3;
            }
        }
    }
}
