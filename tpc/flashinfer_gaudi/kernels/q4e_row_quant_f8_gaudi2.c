// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp universal per-row dynamic BF16 -> FP8 E4M3 (fp8_143) quantizer (LUT-free, 0 spills, VLM-cached!).
// Used both for online activation quantization [K, M] AND 25ms startup quantization of all dense weights [K, N]!
// Supports ANY K % 64 == 0 (K <= 12800 cached in 25.6 KiB VLM; K > 12800 falls back to 2-pass!).
// Tensors (dim 0 fastest):
//   x      bf16 [K, M]
//   q      f8   [K, M]
//   scales f32  [1, M]   (scale[m] = (max(|x[:, m]|) + 1e-8f) / 240.0f)
// Index space: [M]. Params: none.
#include "norm_math_gaudi2.h"

#define RQ_MAX_VECS 100  // 100 x 128 = 12800 bf16 = 25.6 KiB VLM
__local__ bfloat128 rq_vlm[RQ_MAX_VECS];

static inline float64 rq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 rq_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 rq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor x, tensor q, tensor scales)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(x, 0);
    const int nvec = (K + 127) >> 7;
    const int full256 = K >> 8;
    const int rem = K & 255;

    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int m = start[0]; m < end[0]; ++m) {
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
        if (nvec <= RQ_MAX_VECS) {
            int v = 0;
            #pragma loop_unroll(1)
            for (; v + 1 < nvec; v += 2) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                int5 c1c = {(v + 1) << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                const bfloat128 b = v_bf16_ld_tnsr_b(c1c, x, SW_L0CS);
                rq_vlm[v] = a;
                rq_vlm[v + 1] = b;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b));
            }
            if (v < nvec) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                rq_vlm[v] = a;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
            }
        } else {
            for (int v = 0; v < nvec; ++v) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
            }
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = rq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 sc_c = {0, m, 0, 0, 0};
        v_f32_st_tnsr(sc_c, scales, sc_v);

        if (nvec <= RQ_MAX_VECS) {
            #pragma loop_unroll(1)
            for (int p = 0; p < full256; ++p) {
                int5 oc = {p << 8, m, 0, 0, 0};
                v_f8_st_tnsr(oc, q, rq_pair256(rq_vlm[p * 2] * inv_b, rq_vlm[p * 2 + 1] * inv_b));
            }
            if (rem > 0) {
                int5 oc = {full256 << 8, m, 0, 0, 0};
                if (rem <= 128) {
                    v_f8_st_tnsr_partial(oc, q, rq_lo128(rq_vlm[full256 * 2] * inv_b), rem - 1, 0);
                } else {
                    v_f8_st_tnsr_partial(oc, q, rq_pair256(rq_vlm[full256 * 2] * inv_b, rq_vlm[full256 * 2 + 1] * inv_b), rem - 1, 0);
                }
            }
        } else {
            for (int p = 0; p < full256; ++p) {
                int5 c0 = {p << 8, m, 0, 0, 0};
                int5 c1c = {(p << 8) + 128, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS) * inv_b;
                const bfloat128 b = v_bf16_ld_tnsr_b(c1c, x, SW_L0CS) * inv_b;
                v_f8_st_tnsr(c0, q, rq_pair256(a, b));
            }
            if (rem > 0) {
                int5 oc = {full256 << 8, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(oc, x, SW_L0CS) * inv_b;
                if (rem <= 128) {
                    v_f8_st_tnsr_partial(oc, q, rq_lo128(a), rem - 1, 0);
                } else {
                    int5 oc1 = {(full256 << 8) + 128, m, 0, 0, 0};
                    const bfloat128 b = v_bf16_ld_tnsr_b(oc1, x, SW_L0CS) * inv_b;
                    v_f8_st_tnsr_partial(oc, q, rq_pair256(a, b), rem - 1, 0);
                }
            }
        }
    }
}
