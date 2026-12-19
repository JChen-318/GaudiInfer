// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused FP8-Rescale Gate + Mamba-2 Gated RMSNorm + Row-Wide FP8 E4M3 Quantization.
// 4-head (p+=2) zero-stall interleaved SiLU + M5_SUM64_X4 + 4-way rsqrt + L0C-cached weights + BF16 Pass 2!
// Tensors (dim 0 fastest):
//   y_in     f32  [64, 24, T]
//   qkvg_raw bf16 [18432, T]     (gate lives at offset 16896..18431)
//   x_sc     f32  [1, T]         (input FP8 scale for qkvg)
//   w_sc_lin f32  [18432]        (linear FP8 weight scale for qkvg)
//   o_norm   bf16 [1536]
//   out_f8   f8   [1536, T]
//   out_sc   f32  [1, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_og_vlm[12];

// 4-way zero-stall interleaved LUT-free SiLU: y * (g / (1 + exp(-g)))
#define M5_OG_GSILU4(Y0, Y1, Y2, Y3, G0, G1, G2, G3, O0, O1, O2, O3) do { \
    const float64 _c0 = v_f32_max_b(-v_f32_abs_b((G0)), -87.0f); \
    const float64 _c1 = v_f32_max_b(-v_f32_abs_b((G1)), -87.0f); \
    const float64 _c2 = v_f32_max_b(-v_f32_abs_b((G2)), -87.0f); \
    const float64 _c3 = v_f32_max_b(-v_f32_abs_b((G3)), -87.0f); \
    const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f; \
    const float64 _t2 = _c2 * 1.4426950408889634f, _t3 = _c3 * 1.4426950408889634f; \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    const int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
    const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0), _f3 = _t3 - v_convert_i32_to_f32_b(_n3, 0); \
    float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f, _p2 = 0.0013333558f, _p3 = 0.0013333558f; \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.0096181291f); _p3 = v_f32_mac_b(_p3, _f3, 0.0096181291f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, 0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, 0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, 0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
    _p2 = v_f32_mac_b(_p2, _f2, 1.0f);          _p3 = v_f32_mac_b(_p3, _f3, 1.0f); \
    const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23); \
    const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23); \
    const float64 _e2 = _p2 * as_float64((_n2 + 127) << 23); \
    const float64 _e3 = _p3 * as_float64((_n3 + 127) << 23); \
    const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1, _d2 = 1.0f + _e2, _d3 = 1.0f + _e3; \
    float64 _r0 = as_float64((int64)0x7ef127ea - as_int64(_d0)); \
    float64 _r1 = as_float64((int64)0x7ef127ea - as_int64(_d1)); \
    float64 _r2 = as_float64((int64)0x7ef127ea - as_int64(_d2)); \
    float64 _r3 = as_float64((int64)0x7ef127ea - as_int64(_d3)); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r2 = _r2 * (2.0f - _d2 * _r2); _r3 = _r3 * (2.0f - _d3 * _r3); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r2 = _r2 * (2.0f - _d2 * _r2); _r3 = _r3 * (2.0f - _d3 * _r3); \
    const float64 _s0 = v_f32_sel_less_f32_b((G0), 0.0f, _e0 * _r0, _r0); \
    const float64 _s1 = v_f32_sel_less_f32_b((G1), 0.0f, _e1 * _r1, _r1); \
    const float64 _s2 = v_f32_sel_less_f32_b((G2), 0.0f, _e2 * _r2, _r2); \
    const float64 _s3 = v_f32_sel_less_f32_b((G3), 0.0f, _e3 * _r3, _r3); \
    (O0) = (Y0) * ((G0) * _s0); (O1) = (Y1) * ((G1) * _s1); \
    (O2) = (Y2) * ((G2) * _s2); (O3) = (Y3) * ((G3) * _s3); \
} while (0)

#define M5_OG_RSQRT4(X0, X1, X2, X3, R0, R1, R2, R3) do { \
    const float64 _h0 = (X0) * 0.5f, _h1 = (X1) * 0.5f, _h2 = (X2) * 0.5f, _h3 = (X3) * 0.5f; \
    float64 _r0 = as_float64((int64)0x5f3759df - (as_int64((X0)) >> 1)); \
    float64 _r1 = as_float64((int64)0x5f3759df - (as_int64((X1)) >> 1)); \
    float64 _r2 = as_float64((int64)0x5f3759df - (as_int64((X2)) >> 1)); \
    float64 _r3 = as_float64((int64)0x5f3759df - (as_int64((X3)) >> 1)); \
    _r0 = _r0 * (1.5f - _h0 * (_r0 * _r0)); _r1 = _r1 * (1.5f - _h1 * (_r1 * _r1)); \
    _r2 = _r2 * (1.5f - _h2 * (_r2 * _r2)); _r3 = _r3 * (1.5f - _h3 * (_r3 * _r3)); \
    _r0 = _r0 * (1.5f - _h0 * (_r0 * _r0)); _r1 = _r1 * (1.5f - _h1 * (_r1 * _r1)); \
    _r2 = _r2 * (1.5f - _h2 * (_r2 * _r2)); _r3 = _r3 * (1.5f - _h3 * (_r3 * _r3)); \
    (R0) = _r0 * (1.5f - _h0 * (_r0 * _r0)); (R1) = _r1 * (1.5f - _h1 * (_r1 * _r1)); \
    (R2) = _r2 * (1.5f - _h2 * (_r2 * _r2)); (R3) = _r3 * (1.5f - _h3 * (_r3 * _r3)); \
} while (0)

void main(tensor y_in, tensor qkvg_raw, tensor x_sc, tensor w_sc_lin, tensor o_norm,
          tensor out_f8, tensor out_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv64 = 1.0f / 64.0f;

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        bfloat128 mx = (bfloat128)(bf16)0.0f;

        #pragma loop_unroll(1)
        for (int p = 0; p < 12; p += 2) {
            const int h0 = p << 1;
            const int off0 = p << 7;
            const int off1 = off0 + 128;

            int5 yc0 = {0, h0 + 0, t, 0, 0}, yc1 = {0, h0 + 1, t, 0, 0};
            int5 yc2 = {0, h0 + 2, t, 0, 0}, yc3 = {0, h0 + 3, t, 0, 0};
            const float64 y0 = m5_bf16_round(v_f32_ld_tnsr_b(yc0, y_in, SW_L0CS));
            const float64 y1 = m5_bf16_round(v_f32_ld_tnsr_b(yc1, y_in, SW_L0CS));
            const float64 y2 = m5_bf16_round(v_f32_ld_tnsr_b(yc2, y_in, SW_L0CS));
            const float64 y3 = m5_bf16_round(v_f32_ld_tnsr_b(yc3, y_in, SW_L0CS));

            int5 gc0 = {16896 + off0, t, 0, 0, 0}, gc1 = {16896 + off1, t, 0, 0, 0};
            const bfloat128 gb0 = v_bf16_ld_tnsr_b(gc0, qkvg_raw, SW_L0CS);
            const bfloat128 gb1 = v_bf16_ld_tnsr_b(gc1, qkvg_raw, SW_L0CS);

            int5 ws0c = {16896 + off0,      0, 0, 0, 0}, ws1c = {16896 + off0 + 64, 0, 0, 0, 0};
            int5 ws2c = {16896 + off1,      0, 0, 0, 0}, ws3c = {16896 + off1 + 64, 0, 0, 0, 0};
            const float64 ws0 = v_f32_ld_tnsr_b(ws0c, w_sc_lin, 0);
            const float64 ws1 = v_f32_ld_tnsr_b(ws1c, w_sc_lin, 0);
            const float64 ws2 = v_f32_ld_tnsr_b(ws2c, w_sc_lin, 0);
            const float64 ws3 = v_f32_ld_tnsr_b(ws3c, w_sc_lin, 0);

            int5 wc0 = {off0, 0, 0, 0, 0}, wc1 = {off1, 0, 0, 0, 0};
            const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc0, o_norm, 0);
            const bfloat128 wb1 = v_bf16_ld_tnsr_b(wc1, o_norm, 0);

            const float64_pair_t gr0 = m5_bf16_to_f32_linear(gb0);
            const float64_pair_t gr1 = m5_bf16_to_f32_linear(gb1);
            const float64 g0 = m5_bf16_round((gr0.v1 * xs) * ws0);
            const float64 g1 = m5_bf16_round((gr0.v2 * xs) * ws1);
            const float64 g2 = m5_bf16_round((gr1.v1 * xs) * ws2);
            const float64 g3 = m5_bf16_round((gr1.v2 * xs) * ws3);

            float64 yg0, yg1, yg2, yg3;
            M5_OG_GSILU4(y0, y1, y2, y3, g0, g1, g2, g3, yg0, yg1, yg2, yg3);

            float64 s0 = yg0 * yg0, s1 = yg1 * yg1, s2 = yg2 * yg2, s3 = yg3 * yg3;
            M5_SUM64_X4(s0, s1, s2, s3, c4, c2, c1);
            s0 = v_f32_mac_b(s0, inv64, eps);
            s1 = v_f32_mac_b(s1, inv64, eps);
            s2 = v_f32_mac_b(s2, inv64, eps);
            s3 = v_f32_mac_b(s3, inv64, eps);

            float64 inv0, inv1, inv2, inv3;
            M5_OG_RSQRT4(s0, s1, s2, s3, inv0, inv1, inv2, inv3);

            const float64_pair_t wf0 = m5_bf16_to_f32_linear(wb0);
            const float64_pair_t wf1 = m5_bf16_to_f32_linear(wb1);
            const bfloat128 ob0 = m5_f32_pair_to_bf16_linear((yg0 * inv0) * wf0.v1, (yg1 * inv1) * wf0.v2);
            const bfloat128 ob1 = m5_f32_pair_to_bf16_linear((yg2 * inv2) * wf1.v1, (yg3 * inv3) * wf1.v2);
            m5_og_vlm[p]     = ob0;
            m5_og_vlm[p + 1] = ob1;
            mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(ob0), v_bf16_abs_b(ob1)));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        float64 rmax = v_f32_max_b(v_f32_max_b(mxf.v1, mxf.v2), 1.0e-12f);
        rmax = v_f32_max_b(rmax, v_f32_mov_dual_group_all_b(rmax, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        rmax = v_f32_max_b(rmax, v_f32_mov_dual_group_all_b(rmax, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        rmax = v_f32_max_b(rmax, v_f32_mov_group_b(rmax, 0xffffffff, 63, 0));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c4, 0, rmax));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c2, 0, rmax));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c1, 0, rmax));

        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_s, inv_s};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 sc_c = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sc_c, out_sc, sc_v);

        for (int p = 0; p < 12; p += 2) {
            int5 oc = {p << 7, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(m5_og_vlm[p] * inv_b, m5_og_vlm[p + 1] * inv_b));
        }
    }
}
