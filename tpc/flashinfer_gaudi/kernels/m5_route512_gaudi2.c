// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MoE router: 512 experts, sigmoid + score-space load-balancing bias, top-10 with
// lower-index tie-break, normalized unbiased sigmoid weights * routed_scale (3.16), LUT-free.
// 4-way zero-stall interleaved sigmoid + VLM-cached bias/scores (0 VRF spills!) + hoisted masks.
// Tensors (dim 0 fastest):
//   logits f32 [512, T]
//   bias   f32 [512]
//   idx    i32 [10, T]
//   rw     f32 [10, T]
// Scalar param (SRF 0): routed_scale (float, 3.16f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ float64 m5_rt_b[8];
__local__ float64 m5_rt_s[8];

// 4-way zero-stall interleaved LUT-free sigmoid (matches ink_sigmoid bit-for-bit!)
#define M5_RT_SIG4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
    const float64 _c0 = v_f32_max_b(-v_f32_abs_b((X0)), -87.0f); \
    const float64 _c1 = v_f32_max_b(-v_f32_abs_b((X1)), -87.0f); \
    const float64 _c2 = v_f32_max_b(-v_f32_abs_b((X2)), -87.0f); \
    const float64 _c3 = v_f32_max_b(-v_f32_abs_b((X3)), -87.0f); \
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
    (O0) = v_f32_sel_less_f32_b((X0), 0.0f, _e0 * _r0, _r0); \
    (O1) = v_f32_sel_less_f32_b((X1), 0.0f, _e1 * _r1, _r1); \
    (O2) = v_f32_sel_less_f32_b((X2), 0.0f, _e2 * _r2, _r2); \
    (O3) = v_f32_sel_less_f32_b((X3), 0.0f, _e3 * _r3, _r3); \
} while (0)

static inline float64 m5_rt_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 m5_rt_min64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 m5_rt_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

void main(tensor logits, tensor bias, tensor idx, tensor rw, float routed_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const float64 i0 = lane_f,          i1 = lane_f + 64.0f;
    const float64 i2 = lane_f + 128.0f, i3 = lane_f + 192.0f;
    const float64 i4 = lane_f + 256.0f, i5 = lane_f + 320.0f;
    const float64 i6 = lane_f + 384.0f, i7 = lane_f + 448.0f;

    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int g = 0; g < 8; ++g) {
        int5 bc = {g << 6, 0, 0, 0, 0};
        m5_rt_b[g] = v_f32_ld_tnsr_b(bc, bias, 0);
    }

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 l0 = {0,   t, 0, 0, 0}, l1 = {64,  t, 0, 0, 0};
        int5 l2 = {128, t, 0, 0, 0}, l3 = {192, t, 0, 0, 0};
        const float64 x0 = v_f32_ld_tnsr_b(l0, logits, SW_L0CS);
        const float64 x1 = v_f32_ld_tnsr_b(l1, logits, SW_L0CS);
        const float64 x2 = v_f32_ld_tnsr_b(l2, logits, SW_L0CS);
        const float64 x3 = v_f32_ld_tnsr_b(l3, logits, SW_L0CS);
        float64 s0, s1, s2, s3;
        M5_RT_SIG4(x0, x1, x2, x3, s0, s1, s2, s3);
        m5_rt_s[0] = s0; m5_rt_s[1] = s1; m5_rt_s[2] = s2; m5_rt_s[3] = s3;
        float64 p0 = s0 + m5_rt_b[0], p1 = s1 + m5_rt_b[1];
        float64 p2 = s2 + m5_rt_b[2], p3 = s3 + m5_rt_b[3];

        int5 l4 = {256, t, 0, 0, 0}, l5 = {320, t, 0, 0, 0};
        int5 l6 = {384, t, 0, 0, 0}, l7 = {448, t, 0, 0, 0};
        const float64 x4 = v_f32_ld_tnsr_b(l4, logits, SW_L0CS);
        const float64 x5 = v_f32_ld_tnsr_b(l5, logits, SW_L0CS);
        const float64 x6 = v_f32_ld_tnsr_b(l6, logits, SW_L0CS);
        const float64 x7 = v_f32_ld_tnsr_b(l7, logits, SW_L0CS);
        float64 s4, s5, s6, s7;
        M5_RT_SIG4(x4, x5, x6, x7, s4, s5, s6, s7);
        m5_rt_s[4] = s4; m5_rt_s[5] = s5; m5_rt_s[6] = s6; m5_rt_s[7] = s7;
        float64 p4 = s4 + m5_rt_b[4], p5 = s5 + m5_rt_b[5];
        float64 p6 = s6 + m5_rt_b[6], p7 = s7 + m5_rt_b[7];

        float64 out_e = 0.0f, out_s = 0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 10; ++k) {
            const float64 a0 = v_f32_max_b(p0, p1), a1 = v_f32_max_b(p2, p3);
            const float64 a2 = v_f32_max_b(p4, p5), a3 = v_f32_max_b(p6, p7);
            const float64 m = m5_rt_max64(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)), c4, c2, c1);

            const float64 e0 = v_f32_min_b(v_f32_sel_eq_f32_b(p0, m, i0, 1.0e9f), v_f32_sel_eq_f32_b(p1, m, i1, 1.0e9f));
            const float64 e1 = v_f32_min_b(v_f32_sel_eq_f32_b(p2, m, i2, 1.0e9f), v_f32_sel_eq_f32_b(p3, m, i3, 1.0e9f));
            const float64 e2 = v_f32_min_b(v_f32_sel_eq_f32_b(p4, m, i4, 1.0e9f), v_f32_sel_eq_f32_b(p5, m, i5, 1.0e9f));
            const float64 e3 = v_f32_min_b(v_f32_sel_eq_f32_b(p6, m, i6, 1.0e9f), v_f32_sel_eq_f32_b(p7, m, i7, 1.0e9f));
            const float64 best_e = m5_rt_min64(v_f32_min_b(v_f32_min_b(e0, e1), v_f32_min_b(e2, e3)), c4, c2, c1);

            // Tree-reduced unbiased sigmoid score extraction from VLM (zero VRF spills!)
            const float64 sc0 = v_f32_sel_eq_f32_b(i0, best_e, m5_rt_s[0], 0.0f) + v_f32_sel_eq_f32_b(i1, best_e, m5_rt_s[1], 0.0f);
            const float64 sc1 = v_f32_sel_eq_f32_b(i2, best_e, m5_rt_s[2], 0.0f) + v_f32_sel_eq_f32_b(i3, best_e, m5_rt_s[3], 0.0f);
            const float64 sc2 = v_f32_sel_eq_f32_b(i4, best_e, m5_rt_s[4], 0.0f) + v_f32_sel_eq_f32_b(i5, best_e, m5_rt_s[5], 0.0f);
            const float64 sc3 = v_f32_sel_eq_f32_b(i6, best_e, m5_rt_s[6], 0.0f) + v_f32_sel_eq_f32_b(i7, best_e, m5_rt_s[7], 0.0f);
            const float64 best_s = m5_rt_sum64((sc0 + sc1) + (sc2 + sc3), c4, c2, c1);

            out_e = v_f32_sel_eq_f32_b(lane_f, (float)k, best_e, out_e);
            out_s = v_f32_sel_eq_f32_b(lane_f, (float)k, best_s, out_s);

            p0 = v_f32_sel_eq_f32_b(i0, best_e, -1.0e30f, p0);
            p1 = v_f32_sel_eq_f32_b(i1, best_e, -1.0e30f, p1);
            p2 = v_f32_sel_eq_f32_b(i2, best_e, -1.0e30f, p2);
            p3 = v_f32_sel_eq_f32_b(i3, best_e, -1.0e30f, p3);
            p4 = v_f32_sel_eq_f32_b(i4, best_e, -1.0e30f, p4);
            p5 = v_f32_sel_eq_f32_b(i5, best_e, -1.0e30f, p5);
            p6 = v_f32_sel_eq_f32_b(i6, best_e, -1.0e30f, p6);
            p7 = v_f32_sel_eq_f32_b(i7, best_e, -1.0e30f, p7);
        }

        const float64 w_sum = m5_rt_sum64(v_f32_sel_less_f32_b(lane_f, 10.0f, out_s, 0.0f), c4, c2, c1);
        const float64 wn = out_s * (ink_recip(w_sum) * routed_scale);

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx, v_convert_f32_to_i32_b(out_e, SW_RHNE), 9, 0);
        v_f32_st_tnsr_partial(oc, rw, wn, 9, 0);
    }
}
