// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Mamba-2 Gated Output Norm (norm_before_gate=False, group_size=64, activation=silu, LUT-free).
// Precomputed butterfly masks + 2-way interleaved SiLU, SUM64, and RSQRT64 + SW_L0CS streaming loads!
//   o[h] = bf16(RMSNorm_64(bf16(y[h]) * silu(gate[h]), eps) * o_norm_w[h])
// Tensors (dim 0 fastest):
//   y_in   f32  [64, 24, T]
//   qkvg   bf16 [18432, T]      (gate lives at offset 16896..18431)
//   o_norm bf16 [1536]
//   out    bf16 [1536, T]
// Scalar param (SRF 0): eps (float, 1e-5f).
// Index space: [12, T].
#include "m5_math_gaudi2.h"

#define M5_ON_SILU2(X0, X1, O0, O1) do { \
        const float64 _ax0 = -v_f32_abs_b((X0)), _ax1 = -v_f32_abs_b((X1)); \
        const float64 _xc0 = v_f32_min_b(v_f32_max_b(_ax0, -87.0f), 88.0f); \
        const float64 _xc1 = v_f32_min_b(v_f32_max_b(_ax1, -87.0f), 88.0f); \
        const float64 _t0 = _xc0 * 1.4426950408889634f, _t1 = _xc1 * 1.4426950408889634f; \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23); \
        const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23); \
        const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1; \
        float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)); \
        float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
        (O0) = (X0) * v_f32_sel_less_f32_b((X0), 0.0f, _e0 * _r0, _r0); \
        (O1) = (X1) * v_f32_sel_less_f32_b((X1), 0.0f, _e1 * _r1, _r1); \
    } while (0)

void main(tensor y_in, tensor qkvg, tensor o_norm, tensor out, float eps)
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

    for (int p = start[0]; p < end[0]; ++p) {
        const int h0 = p << 1;
        const int off = p << 7;
        int5 wc = {off, 0, 0, 0, 0};
        const float64_pair_t wf = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, o_norm, SW_L0CS));

        #pragma loop_unroll(1)
        for (int t = start[1]; t < end[1]; ++t) {
            int5 yc0 = {0, h0,     t, 0, 0};
            int5 yc1 = {0, h0 + 1, t, 0, 0};
            int5 gc  = {16896 + off, t, 0, 0, 0};
            const float64 y0r = v_f32_ld_tnsr_b(yc0, y_in, SW_L0CS);
            const float64 y1r = v_f32_ld_tnsr_b(yc1, y_in, SW_L0CS);
            const bfloat128 gb = v_bf16_ld_tnsr_b(gc, qkvg, SW_L0CS);

            const float64 y0 = m5_bf16_round(y0r);
            const float64 y1 = m5_bf16_round(y1r);
            const float64_pair_t gf = m5_bf16_to_f32_linear(gb);

            float64 sg0, sg1;
            M5_ON_SILU2(gf.v1, gf.v2, sg0, sg1);
            const float64 yg0 = y0 * sg0;
            const float64 yg1 = y1 * sg1;

            float64 s0 = yg0 * yg0, s1 = yg1 * yg1;
            s0 += v_f32_mov_dual_group_all_b(s0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
            s1 += v_f32_mov_dual_group_all_b(s1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
            s0 += v_f32_mov_dual_group_all_b(s0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            s1 += v_f32_mov_dual_group_all_b(s1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            s0 += v_f32_mov_group_b(s0, 0xffffffff, 63, 0);
            s1 += v_f32_mov_group_b(s1, 0xffffffff, 63, 0);
            s0 += v_f32_shuffle_b(s0, c4, 0, s0); s1 += v_f32_shuffle_b(s1, c4, 0, s1);
            s0 += v_f32_shuffle_b(s0, c2, 0, s0); s1 += v_f32_shuffle_b(s1, c2, 0, s1);
            s0 += v_f32_shuffle_b(s0, c1, 0, s0); s1 += v_f32_shuffle_b(s1, c1, 0, s1);

            const float64 x0 = s0 * inv64 + eps, x1 = s1 * inv64 + eps;
            const float64 h0_r = x0 * 0.5f, h1_r = x1 * 0.5f;
            float64 inv0 = as_float64((int64)0x5f3759df - (as_int64(x0) >> 1));
            float64 inv1 = as_float64((int64)0x5f3759df - (as_int64(x1) >> 1));
            inv0 = inv0 * (1.5f - h0_r * (inv0 * inv0)); inv1 = inv1 * (1.5f - h1_r * (inv1 * inv1));
            inv0 = inv0 * (1.5f - h0_r * (inv0 * inv0)); inv1 = inv1 * (1.5f - h1_r * (inv1 * inv1));
            inv0 = inv0 * (1.5f - h0_r * (inv0 * inv0)); inv1 = inv1 * (1.5f - h1_r * (inv1 * inv1));

            const float64 o0 = (yg0 * inv0) * wf.v1;
            const float64 o1 = (yg1 * inv1) * wf.v2;

            int5 oc = {off, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, m5_f32_pair_to_bf16_linear(o0, o1));
        }
    }
}
