// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Fused Stage-0 Dynamic Grouped Conv + Per-Row FP8 Quant (ZERO extra launch!).
// Tensors (dim 0 fastest):
//   x     bf16 [2560, B]
//   coeff bf16 [640, B]
//   base  bf16 [2560, 2, 2]
//   xc_f8 f8   [2560, B]
//   xc_sc f32  [64, B]
// Index space: [B]. Params: none.

__local__ bfloat128 df2gq_v[20];

static inline float64 df2gq_bcast8(tensor coeff, int g0, int b, uint64 gid) {
    float64 v = 0.0f;
    #pragma loop_unroll(8)
    for (int i = 0; i < 8; ++i) {
        int5 cc = {g0 + i, b, 0, 0, 0};
        const float d = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(cc, coeff));
        v = v_f32_sel_eq_u32_b(gid, (unsigned)i, d, v);
    }
    return v;
}

static inline float64 df2gq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 df2gq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor x, tensor coeff, tensor base, tensor xc_f8, tensor xc_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x, 0);
    const int NV     = H >> 7;  // 20 or 16
    const int NG     = H >> 4;  // 160 or 128
    const int NP     = NV >> 1; // 10 or 8
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 gid   = lanes >> 3;
    const uint64 l8    = lanes & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int b = start[0]; b < end[0]; ++b) {
        bfloat128 mx = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int cg = 0; cg < NV; ++cg) {
            const int col = cg << 7;
            const int g0  = cg << 3;
            int5 bc0 = {col, 0, 0, 0, 0}, xc = {col, b, 0, 0, 0};
            const float64_pair_t bk0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc0, base));
            const float64_pair_t cur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            const float64 d0 = df2gq_bcast8(coeff, g0, b, gid);
            float64_pair_t y = {(bk0.v1 + d0) * cur.v1, (bk0.v2 + d0) * cur.v2};
            if (b > 0) {
                int5 bc1 = {col, 1, 0, 0, 0}, xp = {col, b - 1, 0, 0, 0};
                const float64_pair_t bk1  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc1, base));
                const float64_pair_t prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xp, x));
                const float64 d1 = df2gq_bcast8(coeff, NG + g0, b, gid);
                y.v1 = v_f32_mac_b(bk1.v1 + d1, prev.v1, y.v1);
                y.v2 = v_f32_mac_b(bk1.v2 + d1, prev.v2, y.v2);
            }
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
            df2gq_v[cg] = yb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        const float64 mx64 = df2gq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv  = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        const float64_pair_t invp = {inv, inv};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 scc = {0, b, 0, 0, 0};
        v_f32_st_tnsr(scc, xc_sc, scv);
        #pragma loop_unroll(1)
        for (int p = 0; p < NP; ++p) {
            int5 oc = {p << 8, b, 0, 0, 0};
            v_f8_st_tnsr(oc, xc_f8, df2gq_pair256(df2gq_v[p * 2] * inv_b, df2gq_v[p * 2 + 1] * inv_b));
        }
    }
}
