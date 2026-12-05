// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Fused FP8-Rescale(fc) + hidden_norm + Per-Row FP8 Quant (3 launches -> 1 launch!).
// Replaces fp8_rescale_bf16 + q4e_df2_norm + row_quant_f8 for ingest_context (T=1, 8, 16, 512).
// Tensors (dim 0 fastest):
//   x_raw    bf16 [H=2560, T]
//   x_sc     f32  [64, T]     (may alias out_sc; read once per row before overwrite!)
//   w_sint   f32  [H=2560]    (interleaved FP8 weight scales for fc)
//   norm_w   bf16 [H=2560]    (hidden_norm weight)
//   out_f8   f8   [H=2560, T]
//   out_sc   f32  [64, T]
// Index space: [T]. Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define DF2_NFQ_MAX_NVEC 20
__local__ bfloat128 df2_nfq_v[DF2_NFQ_MAX_NVEC];

static inline float64 df2_nfq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 df2_nfq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor x_raw, tensor x_sc, tensor w_sint, tensor norm_w,
          tensor out_f8, tensor out_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x_raw, 0);
    const int nvec   = H >> 7;  // 20
    const float inv_h = ink_srecip((float)H);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 scc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
        float64 sq = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < nvec; ++v) {
            const int col = v << 7;
            int5 xc = {col, t, 0, 0, 0};
            int5 sc0 = {col, 0, 0, 0, 0}, sc1 = {col + 64, 0, 0, 0, 0};
            float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS));
            xf.v1 = xf.v1 * (v_f32_ld_tnsr_b(sc0, w_sint) * xs);
            xf.v2 = xf.v2 * (v_f32_ld_tnsr_b(sc1, w_sint) * xs);
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(xf);
            df2_nfq_v[v] = xb;
            const float64_pair_t xr = v_convert_bf16_to_f32_all_b(xb);
            sq = v_f32_mac_b(xr.v1, xr.v1, v_f32_mac_b(xr.v2, xr.v2, sq));
        }
        const float64 r = positive_rsqrt(row_sum(sq) * inv_h + eps);
        bfloat128 mx = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int v = 0; v < nvec; ++v) {
            const int col = v << 7;
            int5 wc = {col, 0, 0, 0, 0};
            const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(df2_nfq_v[v]);
            float64_pair_t nrm = {xf.v1 * r, xf.v2 * r};
            const bfloat128 yb = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(nrm), wb);
            df2_nfq_v[v] = yb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        const float64 mx64 = df2_nfq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv  = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        const float64_pair_t invp = {inv, inv};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        v_f32_st_tnsr(scc, out_sc, scv);
        #pragma loop_unroll(1)
        for (int p = 0; p < (nvec >> 1); ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, df2_nfq_pair256(df2_nfq_v[p * 2] * inv_b, df2_nfq_v[p * 2 + 1] * inv_b));
        }
    }
}
