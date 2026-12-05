// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T<=16 Fused QSA Sigmoid Output Gate + Transpose + Per-Row FP8 E4M3 Quantization!
// Eliminates 12 q4e_row_quant_f8 launches + 12 SOB barriers + 2.4 MiB SRAM traffic per Verify16!
// Tensors (dim 0 fastest):
//   pv       bf16 [256, 12*T, 2]
//   gate     bf16 [6144, T]
//   out_f8   f8   [6144, T]
//   out_sc   f32  [64, T]
// Index space: [T] (1 TPC per token, 48 bf16 vectors = 12 KiB VLM). Params: none.
#include "ink_math_gaudi2.h"

__local__ bfloat128 qgq_vlm[48];

static inline float64 qgq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 qgq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor pv, tensor gate, tensor out_f8, tensor out_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NH     = get_dim_size(out_f8, 0) >> 8;  // 24 or 16
    const int G      = NH >> 1;                       // 12 or 8

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < NH; ++h) {
            const int kv  = (h < G) ? 0 : 1;
            const int g   = (h < G) ? h : (h - G);
            const int col = h << 8;
            int5 pc0 = {0,   t * G + g, kv, 0, 0}, pc1 = {128, t * G + g, kv, 0, 0};
            int5 gc0 = {col, t, 0, 0, 0},           gc1 = {col + 128, t, 0, 0, 0};
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc0, pv, SW_L0CS));
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc1, pv, SW_L0CS));
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc0, gate, SW_L0CS));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc1, gate, SW_L0CS));
            const float64_pair_t y0f = {p0.v1 * ink_sigmoid(g0.v1), p0.v2 * ink_sigmoid(g0.v2)};
            const float64_pair_t y1f = {p1.v1 * ink_sigmoid(g1.v1), p1.v2 * ink_sigmoid(g1.v2)};
            const bfloat128 y0 = v_convert_f32_to_bf16_all_b(y0f);
            const bfloat128 y1 = v_convert_f32_to_bf16_all_b(y1f);
            qgq_vlm[h * 2 + 0] = y0;
            qgq_vlm[h * 2 + 1] = y1;
            mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
            mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = qgq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, out_sc, sc_v);

        #pragma loop_unroll(1)
        for (int p = 0; p < NH; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, qgq_pair256(qgq_vlm[p * 2] * inv_b, qgq_vlm[p * 2 + 1] * inv_b));
        }
    }
}
