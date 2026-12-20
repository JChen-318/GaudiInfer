// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 DFlash2 Fused (Optional FP8-Rescale) + Standard RMSNorm (x * w) + (BF16 and/or FP8 Row-Quant).
// Supports H=6656 (52 * 128 = 13,312 B SLM, fits Gaudi2 SmallVLM!).
// Tensors (dim 0 fastest):
//   x_raw   bf16 [H=6656, T]
//   x_sc    f32  [64, T]      (only read when flags & 1; may alias out_sc)
//   w_sint  f32  [H=6656]     (only read when flags & 1)
//   norm_w  bf16 [H=6656]
//   out_bf16 bf16 [H=6656, T] (written when flags & 2)
//   out_f8  f8   [H=6656, T]  (written when flags & 4)
//   out_sc  f32  [64, T]      (written when flags & 4; exclusive 256B cache line per row)
// Scalars: eps_bits (f32 bits), flags (bit 0: use_fp8_in, bit 1: emit_bf16, bit 2: emit_q8).
// Index space: [T].
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_dn_buf[52];

void main(tensor x_raw, tensor x_sc, tensor w_sint, tensor norm_w,
          tensor out_bf16, tensor out_f8, tensor out_sc,
          int eps_bits, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x_raw, 0);
    const int nvec   = H >> 7;  // 52
    const float eps  = as_float(eps_bits);
    const float inv_h = ink_srecip((float)H);
    const int use_fp8   = flags & 1;
    const int emit_bf16 = (flags >> 1) & 1;
    const int emit_q8   = (flags >> 2) & 1;

    for (int t = start[0]; t < end[0]; ++t) {
        float64 xs = (float64)1.0f;
        if (use_fp8) {
            int5 scc = {0, t, 0, 0, 0};
            xs = v_broadcast_element_f32(v_f32_ld_tnsr_b(scc, x_sc, SW_L0CS), 0);
        }
        float64 sq = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < nvec; ++v) {
            const int col = v << 7;
            int5 xc = {col, t, 0, 0, 0};
            float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS));
            if (use_fp8) {
                int5 sc0 = {col, 0, 0, 0, 0}, sc1 = {col + 64, 0, 0, 0, 0};
                xf.v1 = (xf.v1 * xs) * v_f32_ld_tnsr_b(sc0, w_sint, SW_L0CS);
                xf.v2 = (xf.v2 * xs) * v_f32_ld_tnsr_b(sc1, w_sint, SW_L0CS);
            }
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(xf);
            m15_dn_buf[v] = xb;
            const float64_pair_t xr = v_convert_bf16_to_f32_all_b(xb);
            sq = v_f32_mac_b(xr.v1, xr.v1, v_f32_mac_b(xr.v2, xr.v2, sq));
        }
        const float64 r = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
        float64 amax = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < nvec; ++v) {
            const int col = v << 7;
            int5 wc = {col, 0, 0, 0, 0};
            const float64_pair_t nw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(m15_dn_buf[v]);
            float64_pair_t yn = {xf.v1 * r * nw.v1, xf.v2 * r * nw.v2};
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(yn);
            if (emit_bf16) {
                int5 oc = {col, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out_bf16, yb);
            }
            if (emit_q8) {
                m15_dn_buf[v] = yb;
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(yf.v1), v_f32_abs_b(yf.v2)));
            }
        }
        if (emit_q8) {
            const float64 sc_v = (m5_r_max64(amax) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m5_recip64(sc_v);
            int5 scc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc, out_sc, sc_v);
            #pragma loop_unroll(1)
            for (int v = 0; v < nvec; v += 2) {
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(m15_dn_buf[v]);
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(m15_dn_buf[v + 1]);
                float64_pair_t q0 = {y0.v1 * inv_s, y0.v2 * inv_s};
                float64_pair_t q1 = {y1.v1 * inv_s, y1.v2 * inv_s};
                int5 oc = {v << 7, t, 0, 0, 0};
                v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                            v_convert_f32_to_bf16_all_b(q1)));
            }
        }
    }
}
