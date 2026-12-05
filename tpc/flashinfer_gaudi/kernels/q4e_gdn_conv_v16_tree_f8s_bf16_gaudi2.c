// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Fused FP8-Rescale + Tree/Linear GDN Causal Depthwise Conv1d + SiLU + raw save!
// Eliminates 36 standalone q4e_fp8_rescale_bf16 launches on v16_.gdn_qkvz[0..10239]!
// Tensors (dim 0 fastest):
//   qkvz_raw  bf16 [16384, 16]
//   x_sc      f32  [64, 16]
//   w_sint    f32  [16384]       (128-interleaved per-channel FP8 weight scales)
//   conv_in   bf16 [10240, 3]
//   conv_w    bf16 [10240, 4]
//   par_buf   i32  [16]
//   qkv_c     bf16 [10240, 16]
//   conv_raw  bf16 [10240, 16]   (rescaled BF16 raw qkv for path commit!)
// Index space: [80] (80 x 128 = 10240 across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

__local__ int cv16f_a1[16], cv16f_a2[16], cv16f_a3[16];
__local__ float cv16f_xsc[16];
__local__ bfloat128 cv16f_buf[19];

void main(tensor qkvz_raw, tensor x_sc, tensor w_sint, tensor conv_in, tensor conv_w,
          tensor par_buf, tensor qkv_c, tensor conv_raw)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkv_c, 1);
    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
        int5 xc = {0, t, 0, 0, 0};
        cv16f_xsc[t] = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
    }
    for (int t = 0; t < T; ++t) {
        const int a1 = par[t];
        const int a2 = (a1 >= 0) ? par[a1] : (a1 - 1);
        const int a3 = (a2 >= 0) ? par[a2] : (a2 - 1);
        cv16f_a1[t] = 3 + a1;
        cv16f_a2[t] = 3 + a2;
        cv16f_a3[t] = 3 + a3;
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 s0c = {col, 0, 0, 0, 0}, s1c = {col + 64, 0, 0, 0, 0};
        const float64 ws0 = v_f32_ld_tnsr_b(s0c, w_sint, SW_L0CS);
        const float64 ws1 = v_f32_ld_tnsr_b(s1c, w_sint, SW_L0CS);

        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));

        for (int k = 0; k < 3; ++k) {
            int5 sc = {col, k, 0, 0, 0};
            cv16f_buf[k] = v_bf16_ld_tnsr_b(sc, conv_in);
        }
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 tc = {col, t, 0, 0, 0};
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, qkvz_raw, SW_L0CS));
            const float64 xs = (float64)cv16f_xsc[t];
            const float64_pair_t sf = {rf.v1 * (ws0 * xs), rf.v2 * (ws1 * xs)};
            const bfloat128 cur = v_convert_f32_to_bf16_all_b(sf);
            cv16f_buf[3 + t] = cur;
            v_bf16_st_tnsr(tc, conv_raw, cur);

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(cv16f_buf[cv16f_a3[t]]);
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(cv16f_buf[cv16f_a2[t]]);
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(cv16f_buf[cv16f_a1[t]]);
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur);

            float64 a0 = u0.v1 * w0.v1, a1 = u0.v2 * w0.v2;
            a0 = v_f32_mac_b(u1.v1, w1.v1, a0); a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
            a0 = v_f32_mac_b(u2.v1, w2.v1, a0); a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
            a0 = v_f32_mac_b(u3.v1, w3.v1, a0); a1 = v_f32_mac_b(u3.v2, w3.v2, a1);

            // 2-way interleaved EXACT degree-5 + 3-Newton F32 sigmoid (bit-identical to ink_sigmoid!)
            const float64 _c0 = v_f32_max_b(-v_f32_abs_b(a0), -87.0f), _c1 = v_f32_max_b(-v_f32_abs_b(a1), -87.0f);
            const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f;
            const int64   _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);
            const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);
            float64 _p0 = v_f32_mac_b(0.0013333558f, _f0, 0.0096181291f), _p1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f);
            _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f);
            _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f);
            _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f);
            _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f);
            const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23), _e1 = _p1 * as_float64((_n1 + 127) << 23);
            const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1;
            float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)), _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));
            _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
            _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
            _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
            float64_pair_t y = {
                a0 * v_f32_sel_less_f32_b(a0, 0.0f, _e0 * _r0, _r0),
                a1 * v_f32_sel_less_f32_b(a1, 0.0f, _e1 * _r1, _r1),
            };
            v_bf16_st_tnsr(tc, qkv_c, v_convert_f32_to_bf16_all_b(y));
        }
    }
}
