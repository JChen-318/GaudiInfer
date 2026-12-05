// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Pure-FP8 Fused HC Up [8192, 256] + Sigmoid + 4-Stream Mix -> x_in [2048, 1]!
// R=256 fits in ONE single minifloat256 register -> ONLY ONE v_f8_mac_acc32_b per stream per channel (ZERO K-loop)!
// Reuses the exact same FP8 w_up [256, 8192] weight tensor used by MME in Verify/Prefill (~2.5 us total!).
// Tensors (dim 0 fastest):
//   hc_d1   bf16 [256, 1]
//   w_up_f8 f8   [256, 8192]
//   w_up_s  bf16 [8192]        (natural BF16 per-output-row FP8 weight scale)
//   hn      bf16 [8192, 1]
//   x_in    bf16 [2048, 1]
// Index space: [128] (128 x 16 = 2048 channels across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4HCU_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define Q4HCU_SUM64_4(X0, X1, X2, X3) do {                                                          \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, Q4HCU_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, Q4HCU_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, Q4HCU_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, Q4HCU_ALL_DG, (X3));           \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, Q4HCU_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, Q4HCU_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, Q4HCU_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, Q4HCU_ALL_DG, (X3));           \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, 63, (X0));                                          \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, 63, (X1));                                          \
    (X2) += v_f32_mov_group_b((X2), 0xffffffff, 63, (X2));                                          \
    (X3) += v_f32_mov_group_b((X3), 0xffffffff, 63, (X3));                                          \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c4, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c2, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c1, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));         \
} while (0)

static inline float64 q4hcu_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 q4hcu_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor hc_d1, tensor w_up_f8, tensor w_up_s, tensor hn, tensor x_in)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x_in, 0);  // 2048
    const int H2     = H << 1;
    const int H3     = H + H2;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8    = lanes & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((uchar256*)&c4u);
    const uchar256 c2  = *((uchar256*)&c2u);
    const uchar256 c1  = *((uchar256*)&c1u);
    const int64 ilanes = (int64)lanes;

    // Load all 256 elements of hc_d1 ONCE and quantize into ONE minifloat256 register + float64 d_sc!
    int5 dc0 = {0, 0, 0, 0, 0}, dc1 = {128, 0, 0, 0, 0};
    const bfloat128 d0 = v_bf16_ld_tnsr_b(dc0, hc_d1);
    const bfloat128 d1 = v_bf16_ld_tnsr_b(dc1, hc_d1);
    const bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(d0), v_bf16_abs_b(d1));
    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
    const float64 mx64 = q4hcu_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
    const float64 d_sc = (mx64 + 1e-8f) * (1.0f / 240.0f);
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(d_sc));
    inv = inv * (2.0f - d_sc * inv);
    inv = inv * (2.0f - d_sc * inv);
    inv = inv * (2.0f - d_sc * inv);
    const float64_pair_t invp = {inv, inv};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
    const minifloat256 d_f8 = q4hcu_pair256(d0 * inv_b, d1 * inv_b);

    const float256 z256 = {0};

    #pragma loop_unroll(1)
    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int c0 = blk << 4;  // 16 channels per block
        float64 u0e = 0.0f, u0o = 0.0f;
        float64 u1e = 0.0f, u1o = 0.0f;
        float64 u2e = 0.0f, u2o = 0.0f;
        float64 u3e = 0.0f, u3o = 0.0f;

        #pragma loop_unroll(1)
        for (int j = 0; j < 16; ++j) {
            const int c = c0 + j;
            int5 w0 = {0, c,      0, 0, 0};
            int5 w1 = {0, c + H,  0, 0, 0};
            int5 w2 = {0, c + H2, 0, 0, 0};
            int5 w3 = {0, c + H3, 0, 0, 0};
            const float256 a0 = v_f8_mac_acc32_b(d_f8, v_f8_ld_tnsr_b(w0, w_up_f8, SW_L0CS), z256, 0);
            const float256 a1 = v_f8_mac_acc32_b(d_f8, v_f8_ld_tnsr_b(w1, w_up_f8, SW_L0CS), z256, 0);
            const float256 a2 = v_f8_mac_acc32_b(d_f8, v_f8_ld_tnsr_b(w2, w_up_f8, SW_L0CS), z256, 0);
            const float256 a3 = v_f8_mac_acc32_b(d_f8, v_f8_ld_tnsr_b(w3, w_up_f8, SW_L0CS), z256, 0);
            float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
            float64 s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
            float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
            float64 s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
            Q4HCU_SUM64_4(s0, s1, s2, s3);

            const int p = j >> 1;
            if ((j & 1) == 0) {
                u0e = v_f32_sel_eq_i32_b(ilanes, p, s0, u0e);
                u1e = v_f32_sel_eq_i32_b(ilanes, p, s1, u1e);
                u2e = v_f32_sel_eq_i32_b(ilanes, p, s2, u2e);
                u3e = v_f32_sel_eq_i32_b(ilanes, p, s3, u3e);
            } else {
                u0o = v_f32_sel_eq_i32_b(ilanes, p, s0, u0o);
                u1o = v_f32_sel_eq_i32_b(ilanes, p, s1, u1o);
                u2o = v_f32_sel_eq_i32_b(ilanes, p, s2, u2o);
                u3o = v_f32_sel_eq_i32_b(ilanes, p, s3, u3o);
            }
        }

        // Vector-load w_up_s & hn for all 4 streams (only 4 vector loads each, 0 scalar loads!)
        int5 hc0 = {c0,      0, 0, 0, 0};
        int5 hc1 = {c0 + H,  0, 0, 0, 0};
        int5 hc2 = {c0 + H2, 0, 0, 0, 0};
        int5 hc3 = {c0 + H3, 0, 0, 0, 0};
        const float64_pair_t ws0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, w_up_s));
        const float64_pair_t ws1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, w_up_s));
        const float64_pair_t ws2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc2, w_up_s));
        const float64_pair_t ws3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc3, w_up_s));
        const float64_pair_t h0  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, hn));
        const float64_pair_t h1  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, hn));
        const float64_pair_t h2  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc2, hn));
        const float64_pair_t h3  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc3, hn));

        float64_pair_t x;
        x.v1 = (ink_sigmoid(u0e * (ws0.v1 * d_sc)) * h0.v1 + ink_sigmoid(u1e * (ws1.v1 * d_sc)) * h1.v1 +
                ink_sigmoid(u2e * (ws2.v1 * d_sc)) * h2.v1 + ink_sigmoid(u3e * (ws3.v1 * d_sc)) * h3.v1) * 0.25f;
        x.v2 = (ink_sigmoid(u0o * (ws0.v2 * d_sc)) * h0.v2 + ink_sigmoid(u1o * (ws1.v2 * d_sc)) * h1.v2 +
                ink_sigmoid(u2o * (ws2.v2 * d_sc)) * h2.v2 + ink_sigmoid(u3o * (ws3.v2 * d_sc)) * h3.v2) * 0.25f;
        int5 oc = {c0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc, x_in, v_convert_f32_to_bf16_all_b(x), 15, 0);
    }
}
