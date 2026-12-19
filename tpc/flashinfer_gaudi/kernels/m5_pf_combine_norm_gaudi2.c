// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC weighted gather-combine + BF16 round + RMSNorm (L=768, J=10).
// Computes comb[t] = RMSNorm(bf16(sum_{j=0..9} rw[j, t] * y_flat[slot_row[j, t]]), norm_w, eps).
// Upfront 10-pair (row, rw) HBM prefetch + 6-wide unrolled y_flat loads + VLM norm_w + hoisted masks!
// Bit-exact match to m5_moe_combine_norm_gaudi2.c.
// Tensors (dim 0 fastest):
//   y_flat   bf16 [L=768, R_flat]
//   slot_row i32  [J=10, T]
//   rw       f32  [J=10, T]
//   norm_w   bf16 [L=768]
//   comb     bf16 [L=768, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [24].
#include "m5_math_gaudi2.h"

__local__ float64 m5_cn_nw1[6];
__local__ float64 m5_cn_nw2[6];

void main(tensor y_flat, tensor slot_row, tensor rw, tensor norm_w, tensor comb, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int L  = get_dim_size(y_flat, 0);
    const int JJ = get_dim_size(slot_row, 0);
    const int T  = get_dim_size(slot_row, 1);
    const int per = (T + 23) / 24;
    const float inv_L = ink_srecip((float)L);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int v = 0; v < 6; ++v) {
        int5 nc = {v << 7, 0, 0, 0, 0};
        const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(nc, norm_w, 0));
        m5_cn_nw1[v] = p.v1;
        m5_cn_nw2[v] = p.v2;
    }

    int rows[10];
    float ws[10];

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > T) t1 = T;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            // Prefetch all J (row, rw) pairs concurrently before gathering y_flat!
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                rows[j] = s_i32_ld_g((__global__ int*)gen_addr(ic, slot_row));
                ws[j]   = s_f32_ld_g((__global__ float*)gen_addr(ic, rw));
            }

            float64 a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
            float64 a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f, a24 = 0.0f, a25 = 0.0f;

            #pragma loop_unroll(1)
            for (int j = 0; j < JJ; ++j) {
                const int r = rows[j];
                if (r < 0) continue;
                const float64 vw = (float64)ws[j];
                // Issue all 6 concurrent 256B HBM loads for row r!
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, y_flat, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, y_flat, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, y_flat, SW_L0CS);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, y_flat, SW_L0CS);
                const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, y_flat, SW_L0CS);
                const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, y_flat, SW_L0CS);
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t y2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t y3 = v_convert_bf16_to_f32_all_b(b3);
                const float64_pair_t y4 = v_convert_bf16_to_f32_all_b(b4);
                const float64_pair_t y5 = v_convert_bf16_to_f32_all_b(b5);
                a10 = v_f32_mac_b(y0.v1, vw, a10); a20 = v_f32_mac_b(y0.v2, vw, a20);
                a11 = v_f32_mac_b(y1.v1, vw, a11); a21 = v_f32_mac_b(y1.v2, vw, a21);
                a12 = v_f32_mac_b(y2.v1, vw, a12); a22 = v_f32_mac_b(y2.v2, vw, a22);
                a13 = v_f32_mac_b(y3.v1, vw, a13); a23 = v_f32_mac_b(y3.v2, vw, a23);
                a14 = v_f32_mac_b(y4.v1, vw, a14); a24 = v_f32_mac_b(y4.v2, vw, a24);
                a15 = v_f32_mac_b(y5.v1, vw, a15); a25 = v_f32_mac_b(y5.v2, vw, a25);
            }

            const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){a10, a20});
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){a11, a21});
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){a12, a22});
            const bfloat128 mb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){a13, a23});
            const bfloat128 mb4 = v_convert_f32_to_bf16_all_b((float64_pair_t){a14, a24});
            const bfloat128 mb5 = v_convert_f32_to_bf16_all_b((float64_pair_t){a15, a25});

            const float64_pair_t m0 = v_convert_bf16_to_f32_all_b(mb0);
            const float64_pair_t m1 = v_convert_bf16_to_f32_all_b(mb1);
            const float64_pair_t m2 = v_convert_bf16_to_f32_all_b(mb2);
            const float64_pair_t m3 = v_convert_bf16_to_f32_all_b(mb3);
            const float64_pair_t m4 = v_convert_bf16_to_f32_all_b(mb4);
            const float64_pair_t m5 = v_convert_bf16_to_f32_all_b(mb5);

            float64 s0 = v_f32_mac_b(m0.v2, m0.v2, m0.v1 * m0.v1);
            float64 s1 = v_f32_mac_b(m1.v2, m1.v2, m1.v1 * m1.v1);
            float64 s2 = v_f32_mac_b(m2.v2, m2.v2, m2.v1 * m2.v1);
            float64 s3 = v_f32_mac_b(m3.v2, m3.v2, m3.v1 * m3.v1);
            float64 s4 = v_f32_mac_b(m4.v2, m4.v2, m4.v1 * m4.v1);
            float64 s5 = v_f32_mac_b(m5.v2, m5.v2, m5.v1 * m5.v1);
            float64 sq = ((s0 + s1) + (s2 + s3)) + (s4 + s5);
            sq += v_f32_mov_dual_group_all_b(sq, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
            sq += v_f32_mov_dual_group_all_b(sq, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            sq += v_f32_mov_group_b(sq, 0xffffffff, 63, 0);
            sq += v_f32_shuffle_b(sq, c4, 0, sq);
            sq += v_f32_shuffle_b(sq, c2, 0, sq);
            sq += v_f32_shuffle_b(sq, c1, 0, sq);
            const float64 inv_rms = m5_rsqrt64(sq * inv_L + eps);

            float64_pair_t o0 = {(m0.v1 * inv_rms) * m5_cn_nw1[0], (m0.v2 * inv_rms) * m5_cn_nw2[0]};
            float64_pair_t o1 = {(m1.v1 * inv_rms) * m5_cn_nw1[1], (m1.v2 * inv_rms) * m5_cn_nw2[1]};
            float64_pair_t o2 = {(m2.v1 * inv_rms) * m5_cn_nw1[2], (m2.v2 * inv_rms) * m5_cn_nw2[2]};
            float64_pair_t o3 = {(m3.v1 * inv_rms) * m5_cn_nw1[3], (m3.v2 * inv_rms) * m5_cn_nw2[3]};
            float64_pair_t o4 = {(m4.v1 * inv_rms) * m5_cn_nw1[4], (m4.v2 * inv_rms) * m5_cn_nw2[4]};
            float64_pair_t o5 = {(m5.v1 * inv_rms) * m5_cn_nw1[5], (m5.v2 * inv_rms) * m5_cn_nw2[5]};

            v_bf16_st_tnsr((int5){0,   t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o0));
            v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o1));
            v_bf16_st_tnsr((int5){256, t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o2));
            v_bf16_st_tnsr((int5){384, t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o3));
            v_bf16_st_tnsr((int5){512, t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o4));
            v_bf16_st_tnsr((int5){640, t, 0, 0, 0}, comb, v_convert_f32_to_bf16_all_b(o5));
        }
    }
}
