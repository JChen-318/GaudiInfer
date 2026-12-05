// SPDX-License-Identifier: Apache-2.0
// DSpeed fused CodeBridge + MS32 Stage D + Next-Layer Input RMSNorm + Per-Row FP8 E4M3 Quant (100% LUT-free!):
//   if row == 0: out[0] = raw[0]
//   else:        out[row] = bf16((f32(raw[row]) + rms[row] * f32(delta_ms[row-1])) + rms[row] * f32(delta_adj[row-1]))
//   x = bf16((f32(out[row]) * rsqrt(mean(out[row]^2) + eps)) * f32(next_w))
//   (x_c[row], x_s[row]) = row_quant_fp8_e4m3(x)
// Tensors (dim 0 fastest):
//   0 raw       BF16 [H, T]
//   1 delta_ms  BF16 [H, T-1]
//   2 delta_adj BF16 [H, T-1]
//   3 rms_in    F32  [1, T]
//   4 next_w    BF16 [H]
//   5 out       BF16 [H, T]
//   6 x_c       F8   [H, T]
//   7 x_s       F32  [1, T]
// Index space: [T]. Params: float inv_h, float eps.

#include "norm_math_gaudi2.h"

__local__ bfloat128 dbpq_vlm[64];  // up to H = 8192 (16 KiB VLM)

static inline float64 dbpq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 dbpq_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor raw, tensor delta_ms, tensor delta_adj, tensor rms_in, tensor next_w,
          tensor out, tensor x_c, tensor x_s, float inv_h, float eps) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(raw, 0);
    const int tiles = width / 128;  // H = 5120 -> 40 (multiple of 4)
    const int pairs = tiles >> 1;

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int row = start[0]; row < end[0]; ++row) {
        float128 sq0 = {0}, sq1 = {0}, sq2 = {0}, sq3 = {0};

        if (row == 0) {
            for (int tile = 0; tile < tiles; tile += 4) {
                const int c0 = tile * 128, c1 = c0 + 128, c2 = c0 + 256, c3 = c0 + 384;
                int5 ic0 = {c0, 0, 0, 0, 0}, ic1 = {c1, 0, 0, 0, 0};
                int5 ic2 = {c2, 0, 0, 0, 0}, ic3 = {c3, 0, 0, 0, 0};

                const bfloat128 o0 = v_bf16_ld_tnsr_b(ic0, raw, SW_L0CS);
                const bfloat128 o1 = v_bf16_ld_tnsr_b(ic1, raw, SW_L0CS);
                const bfloat128 o2 = v_bf16_ld_tnsr_b(ic2, raw, SW_L0CS);
                const bfloat128 o3 = v_bf16_ld_tnsr_b(ic3, raw, SW_L0CS);

                v_bf16_st_tnsr(ic0, out, o0);
                v_bf16_st_tnsr(ic1, out, o1);
                v_bf16_st_tnsr(ic2, out, o2);
                v_bf16_st_tnsr(ic3, out, o3);

                dbpq_vlm[tile + 0] = o0;
                dbpq_vlm[tile + 1] = o1;
                dbpq_vlm[tile + 2] = o2;
                dbpq_vlm[tile + 3] = o3;

                sq0 = v_bf16_mac_acc32_b(o0, o0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(o1, o1, sq1, (e_no_negation) << 1);
                sq2 = v_bf16_mac_acc32_b(o2, o2, sq2, (e_no_negation) << 1);
                sq3 = v_bf16_mac_acc32_b(o3, o3, sq3, (e_no_negation) << 1);
            }
        } else {
            const int s = row - 1;
            int5 sc = {0, row, 0, 0, 0};
            const float64 r = v_broadcast_element_f32(v_f32_ld_tnsr_b(sc, rms_in), 0);

            for (int tile = 0; tile < tiles; tile += 4) {
                const int c0 = tile * 128, c1 = c0 + 128, c2 = c0 + 256, c3 = c0 + 384;
                int5 ic0 = {c0, row, 0, 0, 0}, ic1 = {c1, row, 0, 0, 0};
                int5 ic2 = {c2, row, 0, 0, 0}, ic3 = {c3, row, 0, 0, 0};
                int5 dc0 = {c0, s,   0, 0, 0}, dc1 = {c1, s,   0, 0, 0};
                int5 dc2 = {c2, s,   0, 0, 0}, dc3 = {c3, s,   0, 0, 0};

                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic0, raw, SW_L0CS));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic1, raw, SW_L0CS));
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic2, raw, SW_L0CS));
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic3, raw, SW_L0CS));

                const float64_pair_t m0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc0, delta_ms, SW_L0CS));
                const float64_pair_t m1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc1, delta_ms, SW_L0CS));
                const float64_pair_t m2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc2, delta_ms, SW_L0CS));
                const float64_pair_t m3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc3, delta_ms, SW_L0CS));

                const float64_pair_t a0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc0, delta_adj, SW_L0CS));
                const float64_pair_t a1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc1, delta_adj, SW_L0CS));
                const float64_pair_t a2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc2, delta_adj, SW_L0CS));
                const float64_pair_t a3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dc3, delta_adj, SW_L0CS));

                float64_pair_t u0 = {(f0.v1 + m0.v1 * r) + a0.v1 * r, (f0.v2 + m0.v2 * r) + a0.v2 * r};
                float64_pair_t u1 = {(f1.v1 + m1.v1 * r) + a1.v1 * r, (f1.v2 + m1.v2 * r) + a1.v2 * r};
                float64_pair_t u2 = {(f2.v1 + m2.v1 * r) + a2.v1 * r, (f2.v2 + m2.v2 * r) + a2.v2 * r};
                float64_pair_t u3 = {(f3.v1 + m3.v1 * r) + a3.v1 * r, (f3.v2 + m3.v2 * r) + a3.v2 * r};

                const bfloat128 o0 = v_convert_f32_to_bf16_all_b(u0);
                const bfloat128 o1 = v_convert_f32_to_bf16_all_b(u1);
                const bfloat128 o2 = v_convert_f32_to_bf16_all_b(u2);
                const bfloat128 o3 = v_convert_f32_to_bf16_all_b(u3);

                v_bf16_st_tnsr(ic0, out, o0);
                v_bf16_st_tnsr(ic1, out, o1);
                v_bf16_st_tnsr(ic2, out, o2);
                v_bf16_st_tnsr(ic3, out, o3);

                dbpq_vlm[tile + 0] = o0;
                dbpq_vlm[tile + 1] = o1;
                dbpq_vlm[tile + 2] = o2;
                dbpq_vlm[tile + 3] = o3;

                sq0 = v_bf16_mac_acc32_b(o0, o0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(o1, o1, sq1, (e_no_negation) << 1);
                sq2 = v_bf16_mac_acc32_b(o2, o2, sq2, (e_no_negation) << 1);
                sq3 = v_bf16_mac_acc32_b(o3, o3, sq3, (e_no_negation) << 1);
            }
        }

        const float64 sum_all = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) +
                                ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
        const float64 rrms = positive_rsqrt(row_sum(sum_all) * inv_h + eps);

        // Pass 2: RMSNorm * next_w in VLM + track row absmax for FP8 quant
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        for (int tile = 0; tile < tiles; tile += 4) {
            const int c0 = tile * 128, c1 = c0 + 128, c2 = c0 + 256, c3 = c0 + 384;
            int5 wc0 = {c0, 0, 0, 0, 0}, wc1 = {c1, 0, 0, 0, 0};
            int5 wc2 = {c2, 0, 0, 0, 0}, wc3 = {c3, 0, 0, 0, 0};

            float64_pair_t v0 = v_convert_bf16_to_f32_all_b(dbpq_vlm[tile + 0]);
            float64_pair_t v1 = v_convert_bf16_to_f32_all_b(dbpq_vlm[tile + 1]);
            float64_pair_t v2 = v_convert_bf16_to_f32_all_b(dbpq_vlm[tile + 2]);
            float64_pair_t v3 = v_convert_bf16_to_f32_all_b(dbpq_vlm[tile + 3]);

            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, next_w));
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, next_w));
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc2, next_w));
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc3, next_w));

            v0.v1 = (v0.v1 * rrms) * w0.v1; v0.v2 = (v0.v2 * rrms) * w0.v2;
            v1.v1 = (v1.v1 * rrms) * w1.v1; v1.v2 = (v1.v2 * rrms) * w1.v2;
            v2.v1 = (v2.v1 * rrms) * w2.v1; v2.v2 = (v2.v2 * rrms) * w2.v2;
            v3.v1 = (v3.v1 * rrms) * w3.v1; v3.v2 = (v3.v2 * rrms) * w3.v2;

            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(v0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(v1);
            const bfloat128 b2 = v_convert_f32_to_bf16_all_b(v2);
            const bfloat128 b3 = v_convert_f32_to_bf16_all_b(v3);

            dbpq_vlm[tile + 0] = b0;
            dbpq_vlm[tile + 1] = b1;
            dbpq_vlm[tile + 2] = b2;
            dbpq_vlm[tile + 3] = b3;

            mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(b0), v_bf16_abs_b(b1)));
            mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(b2), v_bf16_abs_b(b3)));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = dbpq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_s = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv_s = inv_s * (2.0f - scv * inv_s);
        inv_s = inv_s * (2.0f - scv * inv_s);
        inv_s = inv_s * (2.0f - scv * inv_s);
        const float64_pair_t invp = {inv_s, inv_s};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 scc = {0, row, 0, 0, 0};
        v_f32_st_tnsr(scc, x_s, scv);

        // Pass 3: pure VLM FP8 pack + store
        #pragma loop_unroll(1)
        for (int p = 0; p < pairs; ++p) {
            int5 oc = {p << 8, row, 0, 0, 0};
            v_f8_st_tnsr(oc, x_c, dbpq_pair256(dbpq_vlm[p * 2] * inv_b, dbpq_vlm[p * 2 + 1] * inv_b));
        }
    }
}
