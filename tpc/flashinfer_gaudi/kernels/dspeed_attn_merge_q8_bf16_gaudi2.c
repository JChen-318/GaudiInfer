// SPDX-License-Identifier: Apache-2.0
// DSpeed fused Attention Merge + Transpose + Per-Row FP8 E4M3 Quant (ZERO intermediate att HBM write, ZERO transpose!):
//   For each token t in [0..T) and head h in [0..NH):
//     att[t, h, 0..127] = bf16((o1[h, t, 0..127] + o2[h, t, 0..127]) * inv_l[h, t])
//   Quantizes att[t, 0..NH*128-1] directly in VLM -> att_c F8 [NH*128, T], att_s F32 [1, T].
// Tensors (dim 0 fastest):
//   0 o1    F32  [128, T, NH]
//   1 o2    F32  [128, T, NH]
//   2 inv_l F32  [1, T, NH]
//   3 att_c F8   [NH*128, T]
//   4 att_s F32  [1, T]
// Index space: [T]. Params: none.

#define DAMQ_MAX_NH 64
__local__ bfloat128 damq_vlm[DAMQ_MAX_NH];

static inline float64 damq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline bfloat128 damq_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, sp);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline bfloat128 damq_f32_pair_to_bf16(float64 lo, float64 hi) {
    bfloat128 p0 = damq_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = damq_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline minifloat256 damq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor o1, tensor o2, tensor inv_l, tensor att_c, tensor att_s) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NH = get_dim_size(o1, 2);
    const int pairs = NH >> 1;

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < NH; h += 2) {
            int5 lc0 = {0, t, h,     0, 0}, lc1 = {0, t, h + 1, 0, 0};
            const float64 inv0 = v_broadcast_element_f32(v_f32_ld_tnsr_b(lc0, inv_l), 0);
            const float64 inv1 = v_broadcast_element_f32(v_f32_ld_tnsr_b(lc1, inv_l), 0);

            int5 c0a = {0,  t, h,     0, 0}, c0b = {64, t, h,     0, 0};
            int5 c1a = {0,  t, h + 1, 0, 0}, c1b = {64, t, h + 1, 0, 0};
            const float64 y0a = (v_f32_ld_tnsr_b(c0a, o1, SW_L0CS) + v_f32_ld_tnsr_b(c0a, o2, SW_L0CS)) * inv0;
            const float64 y0b = (v_f32_ld_tnsr_b(c0b, o1, SW_L0CS) + v_f32_ld_tnsr_b(c0b, o2, SW_L0CS)) * inv0;
            const float64 y1a = (v_f32_ld_tnsr_b(c1a, o1, SW_L0CS) + v_f32_ld_tnsr_b(c1a, o2, SW_L0CS)) * inv1;
            const float64 y1b = (v_f32_ld_tnsr_b(c1b, o1, SW_L0CS) + v_f32_ld_tnsr_b(c1b, o2, SW_L0CS)) * inv1;

            const bfloat128 b0 = damq_f32_pair_to_bf16(y0a, y0b);
            const bfloat128 b1 = damq_f32_pair_to_bf16(y1a, y1b);
            damq_vlm[h]     = b0;
            damq_vlm[h + 1] = b1;
            mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(b0));
            mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b1));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = damq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_s = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv_s = inv_s * (2.0f - scv * inv_s);
        inv_s = inv_s * (2.0f - scv * inv_s);
        inv_s = inv_s * (2.0f - scv * inv_s);
        const float64_pair_t invp = {inv_s, inv_s};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, att_s, scv);

        #pragma loop_unroll(1)
        for (int p = 0; p < pairs; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, att_c, damq_pair256(damq_vlm[p * 2] * inv_b, damq_vlm[p * 2 + 1] * inv_b));
        }
    }
}
