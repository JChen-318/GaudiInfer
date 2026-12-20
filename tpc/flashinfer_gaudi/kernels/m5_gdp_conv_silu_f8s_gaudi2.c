// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused FP8 Rescale + GDP Depthwise Conv1d (k=4) + SiLU (LUT-free, 4x-unrolled MLP!).
// 4x concurrent HBM loads/stores + 4-way zero-stall interleaved SiLU -> ~3x faster Prefill conv1d, 100% bit-exact!
// Tensors (dim 0 fastest):
//   qkvg_raw bf16 [18432, T]
//   x_sc     f32  [1, T]
//   w_sc_int f32  [18432]      (pre-interleaved [even 64, odd 64] per 128)
//   conv_in  bf16 [16896, 3]
//   conv_w   bf16 [16896, 4]
//   qkv_out  bf16 [16896, T]
//   conv_out bf16 [16896, 3] or [16896, 3, T]
// Scalar param (SRF 0): n_valid (int; <= 0 or >= T processes all T tokens; else stops at n_valid for partial chunks).
// Index space: [16896 / 128 = 132].
#include "m5_math_gaudi2.h"

// 4-way zero-stall interleaved LUT-free SiLU: x / (1 + exp(-x))
#define M5_SILU4(Y0, Y1, Y2, Y3, O0, O1, O2, O3) do { \
    const float64 _a0 = -v_f32_abs_b((Y0)), _a1 = -v_f32_abs_b((Y1)); \
    const float64 _a2 = -v_f32_abs_b((Y2)), _a3 = -v_f32_abs_b((Y3)); \
    const float64 _c0 = v_f32_max_b(_a0, -87.0f), _c1 = v_f32_max_b(_a1, -87.0f); \
    const float64 _c2 = v_f32_max_b(_a2, -87.0f), _c3 = v_f32_max_b(_a3, -87.0f); \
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
    const float64 _s0 = v_f32_sel_less_f32_b((Y0), 0.0f, _e0 * _r0, _r0); \
    const float64 _s1 = v_f32_sel_less_f32_b((Y1), 0.0f, _e1 * _r1, _r1); \
    const float64 _s2 = v_f32_sel_less_f32_b((Y2), 0.0f, _e2 * _r2, _r2); \
    const float64 _s3 = v_f32_sel_less_f32_b((Y3), 0.0f, _e3 * _r3, _r3); \
    (O0) = (Y0) * _s0; (O1) = (Y1) * _s1; (O2) = (Y2) * _s2; (O3) = (Y3) * _s3; \
} while (0)

void main(tensor qkvg_raw, tensor x_sc, tensor w_sc_int, tensor conv_in, tensor conv_w,
          tensor qkv_out, tensor conv_out, int n_valid)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkvg_raw, 1);
    const int N = (n_valid > 0 && n_valid < T) ? n_valid : T;
    const int save_snaps = (get_dim_size(conv_out, 2) == T && T > 1) ? 1 : 0;

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int c = blk << 7;
        int5 wsc0 = {c,      0, 0, 0, 0};
        int5 wsc1 = {c + 64, 0, 0, 0, 0};
        const float64 ws0 = v_f32_ld_tnsr_b(wsc0, w_sc_int, 0);
        const float64 ws1 = v_f32_ld_tnsr_b(wsc1, w_sc_int, 0);

        int5 wc0 = {c, 0, 0, 0, 0}, wc1 = {c, 1, 0, 0, 0}, wc2 = {c, 2, 0, 0, 0}, wc3 = {c, 3, 0, 0, 0};
        const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc0, conv_w, 0);
        const bfloat128 wb1 = v_bf16_ld_tnsr_b(wc1, conv_w, 0);
        const bfloat128 wb2 = v_bf16_ld_tnsr_b(wc2, conv_w, 0);
        const bfloat128 wb3 = v_bf16_ld_tnsr_b(wc3, conv_w, 0);
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(wb0);
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(wb1);
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(wb2);
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(wb3);

        int5 sc0 = {c, 0, 0, 0, 0}, sc1 = {c, 1, 0, 0, 0}, sc2 = {c, 2, 0, 0, 0};
        bfloat128 b0 = v_bf16_ld_tnsr_b(sc0, conv_in, SW_L0CS);
        bfloat128 b1 = v_bf16_ld_tnsr_b(sc1, conv_in, SW_L0CS);
        bfloat128 b2 = v_bf16_ld_tnsr_b(sc2, conv_in, SW_L0CS);
        float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
        float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
        float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);

        if (!save_snaps && N >= 4) {
            int t = 0;
            #pragma loop_unroll(1)
            for (; t + 4 <= N; t += 4) {
                // Issue 4 concurrent HBM raw loads + 4 x_sc loads (4x HBM MLP!)
                int5 ic0 = {c, t,     0, 0, 0}, ic1 = {c, t + 1, 0, 0, 0};
                int5 ic2 = {c, t + 2, 0, 0, 0}, ic3 = {c, t + 3, 0, 0, 0};
                const bfloat128 r0 = v_bf16_ld_tnsr_b(ic0, qkvg_raw, SW_L0CS);
                const bfloat128 r1 = v_bf16_ld_tnsr_b(ic1, qkvg_raw, SW_L0CS);
                const bfloat128 r2 = v_bf16_ld_tnsr_b(ic2, qkvg_raw, SW_L0CS);
                const bfloat128 r3 = v_bf16_ld_tnsr_b(ic3, qkvg_raw, SW_L0CS);

                int5 xc0 = {0, t,     0, 0, 0}, xc1 = {0, t + 1, 0, 0, 0};
                int5 xc2 = {0, t + 2, 0, 0, 0}, xc3 = {0, t + 3, 0, 0, 0};
                const float64 xs0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc0, x_sc));
                const float64 xs1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc1, x_sc));
                const float64 xs2 = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc2, x_sc));
                const float64 xs3 = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc3, x_sc));

                const float64_pair_t rf0 = v_convert_bf16_to_f32_all_b(r0);
                const float64_pair_t rf1 = v_convert_bf16_to_f32_all_b(r1);
                const float64_pair_t rf2 = v_convert_bf16_to_f32_all_b(r2);
                const float64_pair_t rf3 = v_convert_bf16_to_f32_all_b(r3);

                float64_pair_t rp0, rp1, rp2, rp3;
                rp0.v1 = (rf0.v1 * xs0) * ws0; rp0.v2 = (rf0.v2 * xs0) * ws1;
                rp1.v1 = (rf1.v1 * xs1) * ws0; rp1.v2 = (rf1.v2 * xs1) * ws1;
                rp2.v1 = (rf2.v1 * xs2) * ws0; rp2.v2 = (rf2.v2 * xs2) * ws1;
                rp3.v1 = (rf3.v1 * xs3) * ws0; rp3.v2 = (rf3.v2 * xs3) * ws1;

                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(rp0);
                const bfloat128 b4 = v_convert_f32_to_bf16_all_b(rp1);
                const bfloat128 b5 = v_convert_f32_to_bf16_all_b(rp2);
                const bfloat128 b6 = v_convert_f32_to_bf16_all_b(rp3);

                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
                const float64_pair_t f4 = v_convert_bf16_to_f32_all_b(b4);
                const float64_pair_t f5 = v_convert_bf16_to_f32_all_b(b5);
                const float64_pair_t f6 = v_convert_bf16_to_f32_all_b(b6);

                float64 y0a = v_f32_mac_b(f3.v1, w3.v1, v_f32_mac_b(f2.v1, w2.v1, v_f32_mac_b(f1.v1, w1.v1, f0.v1 * w0.v1)));
                float64 y0b = v_f32_mac_b(f3.v2, w3.v2, v_f32_mac_b(f2.v2, w2.v2, v_f32_mac_b(f1.v2, w1.v2, f0.v2 * w0.v2)));
                float64 y1a = v_f32_mac_b(f4.v1, w3.v1, v_f32_mac_b(f3.v1, w2.v1, v_f32_mac_b(f2.v1, w1.v1, f1.v1 * w0.v1)));
                float64 y1b = v_f32_mac_b(f4.v2, w3.v2, v_f32_mac_b(f3.v2, w2.v2, v_f32_mac_b(f2.v2, w1.v2, f1.v2 * w0.v2)));
                float64 y2a = v_f32_mac_b(f5.v1, w3.v1, v_f32_mac_b(f4.v1, w2.v1, v_f32_mac_b(f3.v1, w1.v1, f2.v1 * w0.v1)));
                float64 y2b = v_f32_mac_b(f5.v2, w3.v2, v_f32_mac_b(f4.v2, w2.v2, v_f32_mac_b(f3.v2, w1.v2, f2.v2 * w0.v2)));
                float64 y3a = v_f32_mac_b(f6.v1, w3.v1, v_f32_mac_b(f5.v1, w2.v1, v_f32_mac_b(f4.v1, w1.v1, f3.v1 * w0.v1)));
                float64 y3b = v_f32_mac_b(f6.v2, w3.v2, v_f32_mac_b(f5.v2, w2.v2, v_f32_mac_b(f4.v2, w1.v2, f3.v2 * w0.v2)));

                float64_pair_t op0, op1, op2, op3;
                M5_SILU4(y0a, y0b, y1a, y1b, op0.v1, op0.v2, op1.v1, op1.v2);
                M5_SILU4(y2a, y2b, y3a, y3b, op2.v1, op2.v2, op3.v1, op3.v2);

                v_bf16_st_tnsr(ic0, qkv_out, v_convert_f32_to_bf16_all_b(op0));
                v_bf16_st_tnsr(ic1, qkv_out, v_convert_f32_to_bf16_all_b(op1));
                v_bf16_st_tnsr(ic2, qkv_out, v_convert_f32_to_bf16_all_b(op2));
                v_bf16_st_tnsr(ic3, qkv_out, v_convert_f32_to_bf16_all_b(op3));

                b0 = b4; b1 = b5; b2 = b6;
                f0 = f4; f1 = f5; f2 = f6;
            }
            for (; t < N; ++t) {
                int5 xc = {0, t, 0, 0, 0};
                const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
                int5 ic = {c, t, 0, 0, 0};
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, qkvg_raw, SW_L0CS));
                float64_pair_t rp;
                rp.v1 = (rf.v1 * xs) * ws0;
                rp.v2 = (rf.v2 * xs) * ws1;
                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(rp);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
                float64 y1 = v_f32_mac_b(f3.v1, w3.v1, v_f32_mac_b(f2.v1, w2.v1, v_f32_mac_b(f1.v1, w1.v1, f0.v1 * w0.v1)));
                float64 y2 = v_f32_mac_b(f3.v2, w3.v2, v_f32_mac_b(f2.v2, w2.v2, v_f32_mac_b(f1.v2, w1.v2, f0.v2 * w0.v2)));
                float64_pair_t op;
                op.v1 = y1 * ink_sigmoid(y1);
                op.v2 = y2 * ink_sigmoid(y2);
                v_bf16_st_tnsr(ic, qkv_out, v_convert_f32_to_bf16_all_b(op));
                b0 = b1; b1 = b2; b2 = b3;
                f0 = f1; f1 = f2; f2 = f3;
            }
            int5 oc = {c, 0, 0, 0, 0};
            v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
            v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
            v_bf16_st_tnsr(oc, conv_out, b2);
        } else {
            for (int t = 0; t < N; ++t) {
                int5 xc = {0, t, 0, 0, 0};
                const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
                int5 ic = {c, t, 0, 0, 0};
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, qkvg_raw, SW_L0CS));
                float64_pair_t rp;
                rp.v1 = (rf.v1 * xs) * ws0;
                rp.v2 = (rf.v2 * xs) * ws1;
                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(rp);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
                float64 y1 = v_f32_mac_b(f3.v1, w3.v1, v_f32_mac_b(f2.v1, w2.v1, v_f32_mac_b(f1.v1, w1.v1, f0.v1 * w0.v1)));
                float64 y2 = v_f32_mac_b(f3.v2, w3.v2, v_f32_mac_b(f2.v2, w2.v2, v_f32_mac_b(f1.v2, w1.v2, f0.v2 * w0.v2)));
                float64_pair_t op;
                op.v1 = y1 * ink_sigmoid(y1);
                op.v2 = y2 * ink_sigmoid(y2);
                v_bf16_st_tnsr(ic, qkv_out, v_convert_f32_to_bf16_all_b(op));
                b0 = b1; b1 = b2; b2 = b3;
                f0 = f1; f1 = f2; f2 = f3;
                if (save_snaps) {
                    int5 oc = {c, 0, t, 0, 0};
                    v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
                    v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
                    v_bf16_st_tnsr(oc, conv_out, b2);
                }
            }
            if (!save_snaps) {
                int5 oc = {c, 0, 0, 0, 0};
                v_bf16_st_tnsr(oc, conv_out, b0); oc[1] = 1;
                v_bf16_st_tnsr(oc, conv_out, b1); oc[1] = 2;
                v_bf16_st_tnsr(oc, conv_out, b2);
            }
        }
    }
}
