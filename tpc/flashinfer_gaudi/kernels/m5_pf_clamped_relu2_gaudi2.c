// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC dynamic-length Clamped Squared-ReLU over flat rows [0..exp_base[E]).
// Pure 128-wide bfloat128 4-way interleaved 2-piece BF16-ULP-tuned polynomial (max_t_ulp=1 across all
// positive BF16, zero F32 conversions, zero reciprocals, zero LUTs!) + double-buffered 512-elem HBM prefetch.
// Tensors (dim 0 fastest):
//   act_in   bf16 [F=4096, R_flat]
//   exp_base i32  [E+1=513]   (exp_base[E] = active padded rows R_tot)
//   act_out  bf16 [F=4096, R_flat]  (may alias act_in for in-place execution!)
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [24].
#include "m5_math_gaudi2.h"

void main(tensor act_in, tensor exp_base, tensor act_out, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_in, 0);
    const int E = get_dim_size(exp_base, 0) - 1;
    int5 tc = {E, 0, 0, 0, 0};
    const int r_tot = s_i32_ld_g((__global__ int*)gen_addr(tc, exp_base));
    const int per = (r_tot + 23) / 24;

    // 2-piece BF16-ULP-tuned minimax polynomial for scale * tanh(x / scale) on u = x / scale in [0, 3.875]:
    //   Piece 0 (u < 1.375):  y * (1 + q * (a0 + q * (a1 + q * a2))), q = u^2
    //   Piece 1 (u >= 1.375): min(scale, sb0 + t*(sb1 + t*(sb2 + t*(sb3 + t*sb4)))), t = u - 2.5
    const bf16 inv_s   = (bf16)ink_srecip(clamp_scale);
    const bf16 scale_b = (bf16)clamp_scale;
    const bf16 umax_s  = (bf16)(3.875f * clamp_scale);
    const bf16 u_split = (bf16)1.375f;
    const bf16 u_mid   = (bf16)2.5f;
    const bf16 zero_b  = (bf16)0.0f;

    const bf16 a0_s  = (bf16)(-0.326171875f);
    const bf16 a1_s  = (bf16)(0.1044921875f);
    const bf16 a2_s  = (bf16)(-0.01708984375f);
    const bf16 one_s = (bf16)1.0f;

    const bf16 sb0_s = (bf16)(0.98828125f       * clamp_scale);
    const bf16 sb1_s = (bf16)(0.0257568359375f  * clamp_scale);
    const bf16 sb2_s = (bf16)(-0.0279541015625f * clamp_scale);
    const bf16 sb3_s = (bf16)(0.0216064453125f  * clamp_scale);
    const bf16 sb4_s = (bf16)(-0.00799560546875f * clamp_scale);

#define M5_PF_RELU2_BODY(X0, X1, X2, X3, SD, SR) do { \
        const bfloat128 _y0 = v_bf16_min_b(v_bf16_max_b((X0), zero_b), umax_s); \
        const bfloat128 _y1 = v_bf16_min_b(v_bf16_max_b((X1), zero_b), umax_s); \
        const bfloat128 _y2 = v_bf16_min_b(v_bf16_max_b((X2), zero_b), umax_s); \
        const bfloat128 _y3 = v_bf16_min_b(v_bf16_max_b((X3), zero_b), umax_s); \
        const bfloat128 _u0 = _y0 * inv_s; \
        const bfloat128 _u1 = _y1 * inv_s; \
        const bfloat128 _u2 = _y2 * inv_s; \
        const bfloat128 _u3 = _y3 * inv_s; \
        const bfloat128 _q0 = _u0 * _u0; \
        const bfloat128 _q1 = _u1 * _u1; \
        const bfloat128 _q2 = _u2 * _u2; \
        const bfloat128 _q3 = _u3 * _u3; \
        bfloat128 _p0_0 = v_bf16_mac_b(_q0, a2_s, (bfloat128)a1_s); \
        bfloat128 _p0_1 = v_bf16_mac_b(_q1, a2_s, (bfloat128)a1_s); \
        bfloat128 _p0_2 = v_bf16_mac_b(_q2, a2_s, (bfloat128)a1_s); \
        bfloat128 _p0_3 = v_bf16_mac_b(_q3, a2_s, (bfloat128)a1_s); \
        _p0_0 = v_bf16_mac_b(_p0_0, _q0, (bfloat128)a0_s); \
        _p0_1 = v_bf16_mac_b(_p0_1, _q1, (bfloat128)a0_s); \
        _p0_2 = v_bf16_mac_b(_p0_2, _q2, (bfloat128)a0_s); \
        _p0_3 = v_bf16_mac_b(_p0_3, _q3, (bfloat128)a0_s); \
        _p0_0 = v_bf16_mac_b(_p0_0, _q0, (bfloat128)one_s); \
        _p0_1 = v_bf16_mac_b(_p0_1, _q1, (bfloat128)one_s); \
        _p0_2 = v_bf16_mac_b(_p0_2, _q2, (bfloat128)one_s); \
        _p0_3 = v_bf16_mac_b(_p0_3, _q3, (bfloat128)one_s); \
        _p0_0 = _p0_0 * _y0; _p0_1 = _p0_1 * _y1; _p0_2 = _p0_2 * _y2; _p0_3 = _p0_3 * _y3; \
        const bfloat128 _t0 = _u0 - u_mid; \
        const bfloat128 _t1 = _u1 - u_mid; \
        const bfloat128 _t2 = _u2 - u_mid; \
        const bfloat128 _t3 = _u3 - u_mid; \
        bfloat128 _p1_0 = v_bf16_mac_b(_t0, sb4_s, (bfloat128)sb3_s); \
        bfloat128 _p1_1 = v_bf16_mac_b(_t1, sb4_s, (bfloat128)sb3_s); \
        bfloat128 _p1_2 = v_bf16_mac_b(_t2, sb4_s, (bfloat128)sb3_s); \
        bfloat128 _p1_3 = v_bf16_mac_b(_t3, sb4_s, (bfloat128)sb3_s); \
        _p1_0 = v_bf16_mac_b(_p1_0, _t0, (bfloat128)sb2_s); \
        _p1_1 = v_bf16_mac_b(_p1_1, _t1, (bfloat128)sb2_s); \
        _p1_2 = v_bf16_mac_b(_p1_2, _t2, (bfloat128)sb2_s); \
        _p1_3 = v_bf16_mac_b(_p1_3, _t3, (bfloat128)sb2_s); \
        _p1_0 = v_bf16_mac_b(_p1_0, _t0, (bfloat128)sb1_s); \
        _p1_1 = v_bf16_mac_b(_p1_1, _t1, (bfloat128)sb1_s); \
        _p1_2 = v_bf16_mac_b(_p1_2, _t2, (bfloat128)sb1_s); \
        _p1_3 = v_bf16_mac_b(_p1_3, _t3, (bfloat128)sb1_s); \
        _p1_0 = v_bf16_min_b(v_bf16_mac_b(_p1_0, _t0, (bfloat128)sb0_s), scale_b); \
        _p1_1 = v_bf16_min_b(v_bf16_mac_b(_p1_1, _t1, (bfloat128)sb0_s), scale_b); \
        _p1_2 = v_bf16_min_b(v_bf16_mac_b(_p1_2, _t2, (bfloat128)sb0_s), scale_b); \
        _p1_3 = v_bf16_min_b(v_bf16_mac_b(_p1_3, _t3, (bfloat128)sb0_s), scale_b); \
        const bfloat128 _th0 = v_bf16_sel_less_bf16_b(_u0, u_split, _p0_0, _p1_0); \
        const bfloat128 _th1 = v_bf16_sel_less_bf16_b(_u1, u_split, _p0_1, _p1_1); \
        const bfloat128 _th2 = v_bf16_sel_less_bf16_b(_u2, u_split, _p0_2, _p1_2); \
        const bfloat128 _th3 = v_bf16_sel_less_bf16_b(_u3, u_split, _p0_3, _p1_3); \
        int5 _sc0 = {(SD),       (SR), 0, 0, 0}; \
        int5 _sc1 = {(SD) + 128, (SR), 0, 0, 0}; \
        int5 _sc2 = {(SD) + 256, (SR), 0, 0, 0}; \
        int5 _sc3 = {(SD) + 384, (SR), 0, 0, 0}; \
        v_bf16_st_tnsr(_sc0, act_out, _th0 * _th0); \
        v_bf16_st_tnsr(_sc1, act_out, _th1 * _th1); \
        v_bf16_st_tnsr(_sc2, act_out, _th2 * _th2); \
        v_bf16_st_tnsr(_sc3, act_out, _th3 * _th3); \
    } while (0)

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > r_tot) r1 = r_tot;
        if (r0 >= r1) continue;

        int5 lc0 = {0,   r0, 0, 0, 0};
        int5 lc1 = {128, r0, 0, 0, 0};
        int5 lc2 = {256, r0, 0, 0, 0};
        int5 lc3 = {384, r0, 0, 0, 0};
        bfloat128 x0 = v_bf16_ld_tnsr_b(lc0, act_in, SW_L0CS);
        bfloat128 x1 = v_bf16_ld_tnsr_b(lc1, act_in, SW_L0CS);
        bfloat128 x2 = v_bf16_ld_tnsr_b(lc2, act_in, SW_L0CS);
        bfloat128 x3 = v_bf16_ld_tnsr_b(lc3, act_in, SW_L0CS);

        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            #pragma loop_unroll(1)
            for (int d = 0; d < F - 512; d += 512) {
                int5 pc0 = {d + 512, r, 0, 0, 0};
                int5 pc1 = {d + 640, r, 0, 0, 0};
                int5 pc2 = {d + 768, r, 0, 0, 0};
                int5 pc3 = {d + 896, r, 0, 0, 0};
                const bfloat128 nx0 = v_bf16_ld_tnsr_b(pc0, act_in, SW_L0CS);
                const bfloat128 nx1 = v_bf16_ld_tnsr_b(pc1, act_in, SW_L0CS);
                const bfloat128 nx2 = v_bf16_ld_tnsr_b(pc2, act_in, SW_L0CS);
                const bfloat128 nx3 = v_bf16_ld_tnsr_b(pc3, act_in, SW_L0CS);
                M5_PF_RELU2_BODY(x0, x1, x2, x3, d, r);
                x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
            }
            const int nr = (r + 1 < r1) ? (r + 1) : r;
            int5 pc0 = {0,   nr, 0, 0, 0};
            int5 pc1 = {128, nr, 0, 0, 0};
            int5 pc2 = {256, nr, 0, 0, 0};
            int5 pc3 = {384, nr, 0, 0, 0};
            const bfloat128 nx0 = v_bf16_ld_tnsr_b(pc0, act_in, SW_L0CS);
            const bfloat128 nx1 = v_bf16_ld_tnsr_b(pc1, act_in, SW_L0CS);
            const bfloat128 nx2 = v_bf16_ld_tnsr_b(pc2, act_in, SW_L0CS);
            const bfloat128 nx3 = v_bf16_ld_tnsr_b(pc3, act_in, SW_L0CS);
            M5_PF_RELU2_BODY(x0, x1, x2, x3, F - 512, r);
            x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        }
    }
#undef M5_PF_RELU2_BODY
}
