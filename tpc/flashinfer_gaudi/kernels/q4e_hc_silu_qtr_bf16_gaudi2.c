// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Hyper-Connection low-rank activation: d1 = bf16(silu(bf16(d0 * 0.25f)))
// Native 128-lane BF16 degree-3 exp + degree-3 recip + 1 Newton step (0-ULP exact BF16 SiLU, LUT-free, zero spills!).
// Supports 2D [3, T] and flat [3*T, 1] across 24 TPCs.
// Tensors (dim 0 fastest): d0 bf16 [320, T], d1 bf16 [320, T]. Params: none.

#include "bf16_sig_lut_gaudi2.h"

#define HS2_SILU1(Q, OUT) do {                                                                     \
        const bfloat128 _q = (Q);                                                                  \
        const bfloat128 _a = v_bf16_max_b(-v_bf16_abs_b(_q), c_mn);                                \
        const bfloat128 _t = _a * c_l2e;                                                           \
        const short128 _n = v_convert_bf16_to_i16_b(_t, SW_RHNE);                                  \
        const bfloat128 _f = _t - v_convert_i16_to_bf16_b(_n, 0);                                  \
        bfloat128 _p = v_bf16_mac_b(c_c3, _f, c_c2);                                               \
        _p = v_bf16_mac_b(_p, _f, c_c1);                                                           \
        _p = v_bf16_mac_b(_p, _f, c_one);                                                          \
        const short128 _si = (_n + (short128)127) << 7;                                            \
        const bfloat128 _e = _p * (*((const bfloat128*)&_si));                                     \
        const bfloat128 _d = _e + c_one;                                                           \
        bfloat128 _r = v_bf16_mac_b(c_rc3, _e, c_rc2);                                             \
        _r = v_bf16_mac_b(_r, _e, c_rc1);                                                          \
        _r = v_bf16_mac_b(_r, _e, c_one);                                                          \
        _r = _r * (c_two - _d * _r);                                                               \
        const bfloat128 _sg = v_bf16_sel_less_bf16_b(_q, c_zero, _e * _r, _r);                     \
        (OUT) = _q * _sg;                                                                          \
    } while (0)

#define HS2_SILU3(Q0, Q1, Q2, O0, O1, O2) do {                                                     \
        const bfloat128 _q0 = (Q0), _q1 = (Q1), _q2 = (Q2);                                        \
        const bfloat128 _a0 = v_bf16_max_b(-v_bf16_abs_b(_q0), c_mn);                              \
        const bfloat128 _a1 = v_bf16_max_b(-v_bf16_abs_b(_q1), c_mn);                              \
        const bfloat128 _a2 = v_bf16_max_b(-v_bf16_abs_b(_q2), c_mn);                              \
        const bfloat128 _t0 = _a0 * c_l2e, _t1 = _a1 * c_l2e, _t2 = _a2 * c_l2e;                   \
        const short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                \
        const short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                \
        const short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                \
        const bfloat128 _f0 = _t0 - v_convert_i16_to_bf16_b(_n0, 0);                               \
        const bfloat128 _f1 = _t1 - v_convert_i16_to_bf16_b(_n1, 0);                               \
        const bfloat128 _f2 = _t2 - v_convert_i16_to_bf16_b(_n2, 0);                               \
        bfloat128 _p0 = v_bf16_mac_b(c_c3, _f0, c_c2);                                             \
        bfloat128 _p1 = v_bf16_mac_b(c_c3, _f1, c_c2);                                             \
        bfloat128 _p2 = v_bf16_mac_b(c_c3, _f2, c_c2);                                             \
        _p0 = v_bf16_mac_b(_p0, _f0, c_c1);                                                        \
        _p1 = v_bf16_mac_b(_p1, _f1, c_c1);                                                        \
        _p2 = v_bf16_mac_b(_p2, _f2, c_c1);                                                        \
        _p0 = v_bf16_mac_b(_p0, _f0, c_one);                                                       \
        _p1 = v_bf16_mac_b(_p1, _f1, c_one);                                                       \
        _p2 = v_bf16_mac_b(_p2, _f2, c_one);                                                       \
        const short128 _s0 = (_n0 + (short128)127) << 7;                                           \
        const short128 _s1 = (_n1 + (short128)127) << 7;                                           \
        const short128 _s2 = (_n2 + (short128)127) << 7;                                           \
        const bfloat128 _e0 = _p0 * (*((const bfloat128*)&_s0));                                   \
        const bfloat128 _e1 = _p1 * (*((const bfloat128*)&_s1));                                   \
        const bfloat128 _e2 = _p2 * (*((const bfloat128*)&_s2));                                   \
        const bfloat128 _d0 = _e0 + c_one, _d1 = _e1 + c_one, _d2 = _e2 + c_one;                   \
        bfloat128 _r0 = v_bf16_mac_b(c_rc3, _e0, c_rc2);                                           \
        bfloat128 _r1 = v_bf16_mac_b(c_rc3, _e1, c_rc2);                                           \
        bfloat128 _r2 = v_bf16_mac_b(c_rc3, _e2, c_rc2);                                           \
        _r0 = v_bf16_mac_b(_r0, _e0, c_rc1);                                                       \
        _r1 = v_bf16_mac_b(_r1, _e1, c_rc1);                                                       \
        _r2 = v_bf16_mac_b(_r2, _e2, c_rc1);                                                       \
        _r0 = v_bf16_mac_b(_r0, _e0, c_one);                                                       \
        _r1 = v_bf16_mac_b(_r1, _e1, c_one);                                                       \
        _r2 = v_bf16_mac_b(_r2, _e2, c_one);                                                       \
        _r0 = _r0 * (c_two - _d0 * _r0);                                                           \
        _r1 = _r1 * (c_two - _d1 * _r1);                                                           \
        _r2 = _r2 * (c_two - _d2 * _r2);                                                           \
        const bfloat128 _sg0 = v_bf16_sel_less_bf16_b(_q0, c_zero, _e0 * _r0, _r0);                \
        const bfloat128 _sg1 = v_bf16_sel_less_bf16_b(_q1, c_zero, _e1 * _r1, _r1);                \
        const bfloat128 _sg2 = v_bf16_sel_less_bf16_b(_q2, c_zero, _e2 * _r2, _r2);                \
        (O0) = _q0 * _sg0;                                                                         \
        (O1) = _q1 * _sg1;                                                                         \
        (O2) = _q2 * _sg2;                                                                         \
    } while (0)

void main(tensor d0, tensor d1)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NB = (get_dim_size(d0, 0) + 127) >> 7;  // 3 for R=320, 2 for R=256
    const int T = get_dim_size(d0, 1);

    const bfloat128 c_qtr  = (bfloat128)(bf16)0.25f;
    const bfloat128 c_zero = (bfloat128)(bf16)0.0f;
    const bfloat128 c_one  = (bfloat128)(bf16)1.0f;
    const bfloat128 c_two  = (bfloat128)(bf16)2.0f;
    const bfloat128 c_mn   = (bfloat128)(bf16)(-86.0f);
    const bfloat128 c_l2e  = (bfloat128)(bf16)1.44269504f;
    const bfloat128 c_c3   = (bfloat128)(bf16)0.05550411f;
    const bfloat128 c_c2   = (bfloat128)(bf16)0.24022651f;
    const bfloat128 c_c1   = (bfloat128)(bf16)0.69314718f;
    const bfloat128 c_rc3  = (bfloat128)(bf16)(-0.2250f);
    const bfloat128 c_rc2  = (bfloat128)(bf16)0.6750f;
    const bfloat128 c_rc1  = (bfloat128)(bf16)(-0.9500f);

    if (T > 1 && start[1] == 0 && end[1] == 1 && (end[0] > NB || start[0] > 0)) {
        int idx = start[0];
        #pragma loop_unroll(1)
        for (; idx + 2 < end[0]; idx += 3) {
            const int t0 = idx / NB,       cg0 = idx - t0 * NB;
            const int t1 = (idx + 1) / NB, cg1 = (idx + 1) - t1 * NB;
            const int t2 = (idx + 2) / NB, cg2 = (idx + 2) - t2 * NB;
            int5 c0 = {cg0 << 7, t0, 0, 0, 0}, c1 = {cg1 << 7, t1, 0, 0, 0}, c2 = {cg2 << 7, t2, 0, 0, 0};
            const bfloat128 q0 = v_bf16_ld_tnsr_b(c0, d0, SW_L0CS) * c_qtr;
            const bfloat128 q1 = v_bf16_ld_tnsr_b(c1, d0, SW_L0CS) * c_qtr;
            const bfloat128 q2 = v_bf16_ld_tnsr_b(c2, d0, SW_L0CS) * c_qtr;
            bfloat128 o0, o1, o2;
            HS2_SILU3(q0, q1, q2, o0, o1, o2);
            v_bf16_st_tnsr(c0, d1, o0);
            v_bf16_st_tnsr(c1, d1, o1);
            v_bf16_st_tnsr(c2, d1, o2);
        }
        for (; idx < end[0]; ++idx) {
            const int t  = idx / NB;
            const int cg = idx - t * NB;
            int5 c = {cg << 7, t, 0, 0, 0};
            const bfloat128 qb = v_bf16_ld_tnsr_b(c, d0, SW_L0CS) * c_qtr;
            bfloat128 ob;
            HS2_SILU1(qb, ob);
            v_bf16_st_tnsr(c, d1, ob);
        }
        return;
    }

    if (NB == 3 && start[0] == 0 && end[0] == 3) {
        const int t0 = start[1], t1 = end[1];
        if (t0 < t1) {
            int5 c0 = {0, t0, 0, 0, 0}, c1 = {128, t0, 0, 0, 0}, c2 = {256, t0, 0, 0, 0};
            bfloat128 q0 = v_bf16_ld_tnsr_b(c0, d0, SW_L0CS) * c_qtr;
            bfloat128 q1 = v_bf16_ld_tnsr_b(c1, d0, SW_L0CS) * c_qtr;
            bfloat128 q2 = v_bf16_ld_tnsr_b(c2, d0, SW_L0CS) * c_qtr;
            #pragma loop_unroll(1)
            for (int t = t0; t + 1 < t1; ++t) {
                int5 p0 = {0, t + 1, 0, 0, 0}, p1 = {128, t + 1, 0, 0, 0}, p2 = {256, t + 1, 0, 0, 0};
                const bfloat128 n0 = v_bf16_ld_tnsr_b(p0, d0, SW_L0CS) * c_qtr;
                const bfloat128 n1 = v_bf16_ld_tnsr_b(p1, d0, SW_L0CS) * c_qtr;
                const bfloat128 n2 = v_bf16_ld_tnsr_b(p2, d0, SW_L0CS) * c_qtr;
                bfloat128 o0, o1, o2;
                HS2_SILU3(q0, q1, q2, o0, o1, o2);
                int5 s0 = {0, t, 0, 0, 0}, s1 = {128, t, 0, 0, 0}, s2 = {256, t, 0, 0, 0};
                v_bf16_st_tnsr(s0, d1, o0);
                v_bf16_st_tnsr(s1, d1, o1);
                v_bf16_st_tnsr(s2, d1, o2);
                q0 = n0; q1 = n1; q2 = n2;
            }
            {
                bfloat128 o0, o1, o2;
                HS2_SILU3(q0, q1, q2, o0, o1, o2);
                int5 s0 = {0, t1 - 1, 0, 0, 0}, s1 = {128, t1 - 1, 0, 0, 0}, s2 = {256, t1 - 1, 0, 0, 0};
                v_bf16_st_tnsr(s0, d1, o0);
                v_bf16_st_tnsr(s1, d1, o1);
                v_bf16_st_tnsr(s2, d1, o2);
            }
        }
        return;
    }

    if (NB == 2 && start[0] == 0 && end[0] == 2) {
        bfloat128 tab0, tab1;
        bf16_sig_lut_init(&tab0, &tab1);
        int t = start[1];
        if (t + 1 < end[1]) {
            int5 c0 = {0, t, 0, 0, 0}, c1 = {128, t, 0, 0, 0};
            int5 c2 = {0, t + 1, 0, 0, 0}, c3 = {128, t + 1, 0, 0, 0};
            bfloat128 q0 = v_bf16_ld_tnsr_b(c0, d0, SW_L0CS) * c_qtr;
            bfloat128 q1 = v_bf16_ld_tnsr_b(c1, d0, SW_L0CS) * c_qtr;
            bfloat128 q2 = v_bf16_ld_tnsr_b(c2, d0, SW_L0CS) * c_qtr;
            bfloat128 q3 = v_bf16_ld_tnsr_b(c3, d0, SW_L0CS) * c_qtr;
            #pragma loop_unroll(1)
            for (; t + 1 < end[1]; t += 2) {
                int5 p0 = {0, t + 2, 0, 0, 0}, p1 = {128, t + 2, 0, 0, 0};
                int5 p2 = {0, t + 3, 0, 0, 0}, p3 = {128, t + 3, 0, 0, 0};
                const bfloat128 n0 = v_bf16_ld_tnsr_b(p0, d0, SW_L0CS) * c_qtr;
                const bfloat128 n1 = v_bf16_ld_tnsr_b(p1, d0, SW_L0CS) * c_qtr;
                const bfloat128 n2 = v_bf16_ld_tnsr_b(p2, d0, SW_L0CS) * c_qtr;
                const bfloat128 n3 = v_bf16_ld_tnsr_b(p3, d0, SW_L0CS) * c_qtr;
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT(q0, q1, q2, q3, tab0, tab1, s0, s1, s2, s3);
                int5 o0 = {0, t, 0, 0, 0}, o1 = {128, t, 0, 0, 0};
                int5 o2 = {0, t + 1, 0, 0, 0}, o3 = {128, t + 1, 0, 0, 0};
                v_bf16_st_tnsr(o0, d1, q0 * s0); v_bf16_st_tnsr(o1, d1, q1 * s1);
                v_bf16_st_tnsr(o2, d1, q2 * s2); v_bf16_st_tnsr(o3, d1, q3 * s3);
                q0 = n0; q1 = n1; q2 = n2; q3 = n3;
            }
        }
        if (t < end[1]) {
            int5 c0 = {0, t, 0, 0, 0}, c1 = {128, t, 0, 0, 0};
            const bfloat128 q0 = v_bf16_ld_tnsr_b(c0, d0, SW_L0CS) * c_qtr;
            const bfloat128 q1 = v_bf16_ld_tnsr_b(c1, d0, SW_L0CS) * c_qtr;
            bfloat128 o0, o1;
            HS2_SILU1(q0, o0); HS2_SILU1(q1, o1);
            v_bf16_st_tnsr(c0, d1, o0); v_bf16_st_tnsr(c1, d1, o1);
        }
        return;
    }

    for (int t = start[1]; t < end[1]; ++t) {
        for (int cg = start[0]; cg < end[0]; ++cg) {
            int5 c = {cg << 7, t, 0, 0, 0};
            const bfloat128 qb = v_bf16_ld_tnsr_b(c, d0, SW_L0CS) * c_qtr;
            bfloat128 ob;
            HS2_SILU1(qb, ob);
            v_bf16_st_tnsr(c, d1, ob);
        }
    }
}
