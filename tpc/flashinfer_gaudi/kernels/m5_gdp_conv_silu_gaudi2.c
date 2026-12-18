// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP causal depthwise conv1d (k=4, no bias) + SiLU (LUT-free, Direct & Synapse safe).
// Cross-token HBM prefetch + 2-way zero-stall interleaved SiLU (exp + Newton recip)!
// Reads qkv [0..16895, t] directly from fused qkvg [18432, T] (zero slice copy!).
// Tensors (dim 0 fastest):
//   qkvg     bf16 [18432, T]
//   conv_in  bf16 [16896, 3]
//   conv_w   bf16 [16896, 4]
//   qkv_out  bf16 [16896, T]
//   conv_out bf16 [16896, 3]
// Index space: [16896 / 128 = 132]. Params: none.
#include "m5_math_gaudi2.h"

#define M5_SILU2(X0, X1, O0, O1) do { \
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

void main(tensor qkvg, tensor conv_in, tensor conv_w, tensor qkv_out, tensor conv_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkvg, 1);
    const int save_snaps = (get_dim_size(conv_out, 2) == T && T > 1) ? 1 : 0;
    if (T <= 0) return;

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int c = blk << 7;
        int5 wc = {c, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 1;
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 2;
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 3;
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS));

        int5 sc = {c, 0, 0, 0, 0};
        bfloat128 b0 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 1;
        bfloat128 b1 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS); sc[1] = 2;
        bfloat128 b2 = v_bf16_ld_tnsr_b(sc, conv_in, SW_L0CS);

        float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
        float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
        float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);

        int5 xc = {c, 0, 0, 0, 0};
        bfloat128 bx = v_bf16_ld_tnsr_b(xc, qkvg, SW_L0CS);

        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            const int nt = (t + 1 < T) ? (t + 1) : t;
            int5 nc = {c, nt, 0, 0, 0};
            const bfloat128 bx_next = v_bf16_ld_tnsr_b(nc, qkvg, SW_L0CS);
            const float64_pair_t fx = v_convert_bf16_to_f32_all_b(bx);

            float64 y1 = f0.v1 * w0.v1;
            float64 y2 = f0.v2 * w0.v2;
            y1 = v_f32_mac_b(f1.v1, w1.v1, y1);
            y2 = v_f32_mac_b(f1.v2, w1.v2, y2);
            y1 = v_f32_mac_b(f2.v1, w2.v1, y1);
            y2 = v_f32_mac_b(f2.v2, w2.v2, y2);
            y1 = v_f32_mac_b(fx.v1, w3.v1, y1);
            y2 = v_f32_mac_b(fx.v2, w3.v2, y2);

            float64_pair_t op;
            M5_SILU2(y1, y2, op.v1, op.v2);
            int5 oc_q = {c, t, 0, 0, 0};
            v_bf16_st_tnsr(oc_q, qkv_out, v_convert_f32_to_bf16_all_b(op));

            b0 = b1; b1 = b2; b2 = bx;
            f0 = f1; f1 = f2; f2 = fx;
            bx = bx_next;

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
