// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused FP8 MME Epilogue Rescale + Hyper-Connection Residual Injection + Group RMSNorm!
// Eliminates 48 q4e_fp8_rescale_bf16 launches + 48 SOB barriers + 48 SRAM round-trips per Verify16/Verify8!
//   y[c, t] = bf16(f32(y_raw[c, t]) * (w_sint[c] * x_sc[0, t]))
//   h_out[g*2560 + c, t] = bf16(h[g*2560 + c, t] + bf16(y[c, t] * inj[g, t]))
//   hn_out[g*2560 + c, t] = bf16((f32(h_out) * rsqrt(mean(h_out^2) + eps)) * (1.0f + f32(norm_w)))
// Tensors (dim 0 fastest):
//   h       bf16 [10240, T]
//   y_raw   bf16 [2560, T]
//   x_sc    f32  [64, T]
//   w_sint  f32  [2560]      (128-interleaved per-channel FP8 weight scales)
//   inj_raw bf16 [4, T]
//   norm_w  bf16 [10240]
//   h_out   bf16 [10240, T]
//   hn_out  bf16 [10240, T]
// Index space: [4 * T, 1] (24 TPCs). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 hcinf_xv[20];

static inline float64 hcinf_sig_f32(float64 x) {
    const float64 xc = v_f32_max_b(-v_f32_abs_b(x), -87.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0555041087f;
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 e = p * as_float64((n + 127) << 23);
    const float64 d = 1.0f + e;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return v_f32_sel_less_f32_b(x, 0.0f, e * r, r);
}

static inline bfloat128 hcinf_scale(bfloat128 raw, float64 s0, float64 s1, float64 xs) {
    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(raw);
    const float64_pair_t of = {yf.v1 * (s0 * xs), yf.v2 * (s1 * xs)};
    return v_convert_f32_to_bf16_all_b(of);
}

void main(tensor h, tensor y_raw, tensor x_sc, tensor w_sint, tensor inj_raw, tensor norm_w,
          tensor h_out, tensor hn_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H  = get_dim_size(y_raw, 0);
    const int NV = H >> 7;
    const float inv_gs = (H == 2048) ? (1.0f / 2048.0f) : (1.0f / 2560.0f);

    #pragma loop_unroll(1)
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t    = idx >> 2;
        const int g    = idx & 3;
        const int base = g * H;

        int5 xsc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xsc, x_sc));
        int5 ic = {g, t, 0, 0, 0};
        const float64 r_raw = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        const float64 s = hcinf_sig_f32(r_raw);
        float64_pair_t wp = {2.0f * s, 2.0f * s};
        const bfloat128 wb = v_convert_f32_to_bf16_all_b(wp);

        float128 s0 = {0}, s1 = {0};
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            const int c0 = v << 7;
            const int c1 = c0 + 128;
            int5 yc0 = {c0, t, 0, 0, 0}, yc1 = {c1, t, 0, 0, 0};
            int5 sc0a = {c0, 0, 0, 0, 0}, sc0b = {c0 + 64, 0, 0, 0, 0};
            int5 sc1a = {c1, 0, 0, 0, 0}, sc1b = {c1 + 64, 0, 0, 0, 0};
            int5 hc0 = {base + c0, t, 0, 0, 0}, hc1 = {base + c1, t, 0, 0, 0};
            const bfloat128 yr0 = v_bf16_ld_tnsr_b(yc0, y_raw, SW_L0CS);
            const bfloat128 yr1 = v_bf16_ld_tnsr_b(yc1, y_raw, SW_L0CS);
            const float64 ws0a = v_f32_ld_tnsr_b(sc0a, w_sint, SW_L0CS);
            const float64 ws0b = v_f32_ld_tnsr_b(sc0b, w_sint, SW_L0CS);
            const float64 ws1a = v_f32_ld_tnsr_b(sc1a, w_sint, SW_L0CS);
            const float64 ws1b = v_f32_ld_tnsr_b(sc1b, w_sint, SW_L0CS);
            const bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
            const bfloat128 h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);

            const bfloat128 y0 = hcinf_scale(yr0, ws0a, ws0b, xs);
            const bfloat128 y1 = hcinf_scale(yr1, ws1a, ws1b, xs);
            const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(y0, wb));
            const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(y1, wb));
            hcinf_xv[v]     = o0;
            hcinf_xv[v + 1] = o1;
            v_bf16_st_tnsr(hc0, h_out, o0);
            v_bf16_st_tnsr(hc1, h_out, o1);
            s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0);
            s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);
        }

        const float64 tot = (s0.v1 + s0.v2) + (s1.v1 + s1.v2);
        const float64 inv = positive_rsqrt(row_sum(tot) * inv_gs + eps);

        #pragma loop_unroll(1)
        for (int i = 0; i < NV; i += 2) {
            const int col0 = base + (i << 7), col1 = col0 + 128;
            int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
            const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, norm_w));
            const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, norm_w));
            const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(hcinf_xv[i]);
            const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(hcinf_xv[i + 1]);
            float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
            float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
            int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
            v_bf16_st_tnsr(nc0, hn_out, v_convert_f32_to_bf16_all_b(n0));
            v_bf16_st_tnsr(nc1, hn_out, v_convert_f32_to_bf16_all_b(n1));
        }
    }
}
