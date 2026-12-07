// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused HC Down FP8-Rescale + 0.25x BF16 SiLU + Per-Row FP8 Quant (ZERO extra launches, ZERO SRAM RMW races!).
// Replaces q4e_fp8_rescale_bf16 + q4e_hc_silu_qtr_bf16 + q4e_row_quant_f8 (3 launches -> 1 launch!).
// Runs 1 TPC per 4 consecutive tokens (4 * 320 = 1280 B = 5 * 256B SRAM cache lines -> 100% race-free!).
// Tensors (dim 0 fastest):
//   d0_raw    bf16 [320, T]
//   hn_sc     f32  [64, T]    (may alias d1_sc; read before overwrite!)
//   w_dn_sint f32  [384]      (128-interleaved scales; lanes 320..383 are 0.0f)
//   d1_f8     f8   [320, T]
//   d1_sc     f32  [64, T]
// Index space: [(T + 3) / 4] (R>256) or [T] (R==256). Params: none.
#include "bf16_sig_lut_gaudi2.h"

static inline float64 hsfq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 hsfq_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 hsfq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor d0_raw, tensor hn_sc, tensor w_dn_sint, tensor d1_f8, tensor d1_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int R      = get_dim_size(d0_raw, 0);  // 256 or 320
    const int T      = get_dim_size(d0_raw, 1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int5 wc0 = {0, 0, 0, 0, 0},   wc1 = {64, 0, 0, 0, 0};
    int5 wc2 = {128, 0, 0, 0, 0}, wc3 = {192, 0, 0, 0, 0};
    const float64 ws0a = v_f32_ld_tnsr_b(wc0, w_dn_sint, SW_L0CS);
    const float64 ws0b = v_f32_ld_tnsr_b(wc1, w_dn_sint, SW_L0CS);
    const float64 ws1a = v_f32_ld_tnsr_b(wc2, w_dn_sint, SW_L0CS);
    const float64 ws1b = v_f32_ld_tnsr_b(wc3, w_dn_sint, SW_L0CS);

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    // Compact <=10 KiB unified SWP path for R==256 (fits 100% inside 16 KiB TPC L0 I-Cache for all 81x Verify calls!)
    if (R == 256) {
        if (start[0] >= end[0]) return;
        int t = start[0];
        int5 sc_n = {0, t, 0, 0, 0}, r0 = {0, t, 0, 0, 0}, r1 = {128, t, 0, 0, 0};
        float64 hs_v = v_f32_ld_tnsr_b(sc_n, hn_sc, SW_L0CS);
        bfloat128 d0 = v_bf16_ld_tnsr_b(r0, d0_raw, SW_L0CS);
        bfloat128 d1 = v_bf16_ld_tnsr_b(r1, d0_raw, SW_L0CS);
        #pragma loop_unroll(1)
        for (; t < end[0]; ++t) {
            const float64 hq = hs_v * 0.25f;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(d0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(d1);
            if (t + 1 < end[0]) {
                sc_n[1] = t + 1; r0[1] = t + 1; r1[1] = t + 1;
                hs_v = v_f32_ld_tnsr_b(sc_n, hn_sc, SW_L0CS);
                d0 = v_bf16_ld_tnsr_b(r0, d0_raw, SW_L0CS);
                d1 = v_bf16_ld_tnsr_b(r1, d0_raw, SW_L0CS);
            }
            const float64_pair_t p0 = {f0.v1 * (ws0a * hq), f0.v2 * (ws0b * hq)};
            const float64_pair_t p1 = {f1.v1 * (ws1a * hq), f1.v2 * (ws1b * hq)};
            const bfloat128 q0 = v_convert_f32_to_bf16_all_b(p0);
            const bfloat128 q1 = v_convert_f32_to_bf16_all_b(p1);
            bfloat128 s0, s1;
            BF16_SIG2_LUT(q0, q1, tab0, tab1, s0, s1);
            const bfloat128 o0 = q0 * s0, o1 = q1 * s1;
            const bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1));
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
            const float64 mx64 = hsfq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            const float64_pair_t invp = {inv, inv};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
            int5 oc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(oc, d1_sc, scv);
            v_f8_st_tnsr(oc, d1_f8, hsfq_pair256(o0 * inv_b, o1 * inv_b));
        }
        return;
    }

    int5 wc4 = {256, 0, 0, 0, 0}, wc5 = {320, 0, 0, 0, 0};
    const float64 ws2a = v_f32_ld_tnsr_b(wc4, w_dn_sint, SW_L0CS);
    const float64 ws2b = v_f32_ld_tnsr_b(wc5, w_dn_sint, SW_L0CS);

    #pragma loop_unroll(1)
    for (int tg = start[0]; tg < end[0]; ++tg) {
        const int t0 = tg << 2;
        int t1 = t0 + 4;
        if (t1 > T) t1 = T;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            int5 sc_c = {0, t, 0, 0, 0};
            const float64 hns_q = (float64)(s_f32_ld_g((__global__ float*)gen_addr(sc_c, hn_sc)) * 0.25f);
            int5 rc0 = {0, t, 0, 0, 0}, rc1 = {128, t, 0, 0, 0}, rc2 = {256, t, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc0, d0_raw, SW_L0CS));
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc1, d0_raw, SW_L0CS));
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc2, d0_raw, SW_L0CS));
            const float64_pair_t p0 = {f0.v1 * (ws0a * hns_q), f0.v2 * (ws0b * hns_q)};
            const float64_pair_t p1 = {f1.v1 * (ws1a * hns_q), f1.v2 * (ws1b * hns_q)};
            const float64_pair_t p2 = {f2.v1 * (ws2a * hns_q), f2.v2 * (ws2b * hns_q)};
            const bfloat128 q0 = v_convert_f32_to_bf16_all_b(p0);
            const bfloat128 q1 = v_convert_f32_to_bf16_all_b(p1);
            const bfloat128 q2 = v_convert_f32_to_bf16_all_b(p2);

            bfloat128 s0, s1, s2, s3;
            BF16_SIG2_LUT(q0, q1, tab0, tab1, s0, s1);
            BF16_SIG2_LUT(q2, q2, tab0, tab1, s2, s3);
            (void)s3;
            const bfloat128 o0 = q0 * s0, o1 = q1 * s1, o2 = q2 * s2;

            const bfloat128 mxb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1)), v_bf16_abs_b(o2));
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
            const float64 mx64 = hsfq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            inv = inv * (2.0f - scv * inv);
            const float64_pair_t invp = {inv, inv};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

            v_f32_st_tnsr(sc_c, d1_sc, scv);
            int5 oc0 = {0, t, 0, 0, 0}, oc1 = {256, t, 0, 0, 0};
            v_f8_st_tnsr(oc0, d1_f8, hsfq_pair256(o0 * inv_b, o1 * inv_b));
            if (R > 256) v_f8_st_tnsr_partial(oc1, d1_f8, hsfq_lo128(o2 * inv_b), 63, 0);
        }
    }
}
