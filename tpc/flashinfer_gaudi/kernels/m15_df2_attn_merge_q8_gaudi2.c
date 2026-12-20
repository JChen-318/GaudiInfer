// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Fused Attention Merge + Transpose + Per-Row FP8 Quant (ZERO extra launch!).
// Tensors (dim 0 fastest):
//   o_ctx bf16 [128, B*4, 8]
//   o_blk bf16 [128, B*4, 8]
//   ao_f8 f8   [4096, B]
//   ao_sc f32  [64, B]
// Index space: [B]. Params: none.

__local__ bfloat128 df2amq_v[32];

static inline float64 df2amq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 df2amq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor o_ctx, tensor o_blk, tensor ao_f8, tensor ao_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NH     = get_dim_size(ao_f8, 0) >> 7;  // 32 or 16
    const int KV     = get_dim_size(o_ctx, 2);       // 8 or 2
    const int G      = NH / KV;                      // 4 or 8
    const int NP     = NH >> 1;                      // 16 or 8
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int b = start[0]; b < end[0]; ++b) {
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < NH; h += 2) {
            const int kv0 = h / G, g0 = h - kv0 * G;
            const int kv1 = (h + 1) / G, g1 = (h + 1) - kv1 * G;
            int5 s0 = {0, b * G + g0, kv0, 0, 0};
            int5 s1 = {0, b * G + g1, kv1, 0, 0};
            const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(s0, o_ctx, SW_L0CS));
            const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(s0, o_blk, SW_L0CS));
            const float64_pair_t c1f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(s1, o_ctx, SW_L0CS));
            const float64_pair_t k1f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(s1, o_blk, SW_L0CS));
            const float64_pair_t r0 = {c0.v1 + k0.v1, c0.v2 + k0.v2};
            const float64_pair_t r1 = {c1f.v1 + k1f.v1, c1f.v2 + k1f.v2};
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(r0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(r1);
            df2amq_v[h]     = b0;
            df2amq_v[h + 1] = b1;
            mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(b0));
            mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b1));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = df2amq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv  = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        const float64_pair_t invp = {inv, inv};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 scc = {0, b, 0, 0, 0};
        v_f32_st_tnsr(scc, ao_sc, scv);
        #pragma loop_unroll(1)
        for (int p = 0; p < NP; ++p) {
            int5 oc = {p << 8, b, 0, 0, 0};
            v_f8_st_tnsr(oc, ao_f8, df2amq_pair256(df2amq_v[p * 2] * inv_b, df2amq_v[p * 2 + 1] * inv_b));
        }
    }
}
