// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp fused MoE combine + gated shared expert + MLP Hyper-Connection residual injection (LUT-free).
//   y_moe[c, t] = bf16(sum_{j=0..J-1} rw[j, t] * ys[c, j, t] + sigmoid(sh_gate[0, t]) * sh_dn[c, t])
//   inj[s, t]   = bf16(2.0f * sigmoid(inj_raw[s, t] * 0.25f))
//   h_out[s*H + c, t] = bf16(h[s*H + c, t] + bf16(y_moe[c, t] * inj[s, t]))
// Tensors (dim 0 fastest):
//   ys      bf16 [H=2560, J=10, T]
//   rw      f32  [J=10, T]
//   sh_dn   bf16 [H=2560, T]
//   sh_gate bf16 [1, T]
//   h       bf16 [10240, T]
//   inj_raw bf16 [4, T]
//   h_out   bf16 [10240, T]
// Index space: [20, T] (20 x 128 = 2560). Params: none.
#include "ink_math_gaudi2.h"

static inline float64 q4e_bf16r_v(float64 v) {
    float64_pair_t p;
    p.v1 = v; p.v2 = v;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

void main(tensor ys, tensor rw, tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw, tensor h_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(ys, 0);
    const int J = get_dim_size(ys, 1);

    float rw_s[16];
    float64 inj_v[4];

    for (int t = start[1]; t < end[1]; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 rc = {j, t, 0, 0, 0};
            rw_s[j] = s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
        }
        int5 sgc = {0, t, 0, 0, 0};
        const float sh_g_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
        const float64 sgv = q4e_bf16r_v(ink_sigmoid((float64)sh_g_raw));
        for (int s = 0; s < 4; ++s) {
            int5 ic = {s, t, 0, 0, 0};
            const float raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw));
            inj_v[s] = q4e_bf16r_v(2.0f * ink_sigmoid((float64)(raw * 0.25f)));
        }

        for (int c = start[0]; c < end[0]; ++c) {
            const int col = c << 7;
            float64 a0 = 0.0f, a1 = 0.0f;
            for (int j = 0; j < J; ++j) {
                int5 yc = {col, j, t, 0, 0};
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys));
                const float64 wj = (float64)rw_s[j];
                a0 = v_f32_mac_b(yf.v1, wj, a0);
                a1 = v_f32_mac_b(yf.v2, wj, a1);
            }
            int5 sc = {col, t, 0, 0, 0};
            const float64_pair_t shf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sh_dn));
            float64_pair_t shp;
            shp.v1 = shf.v1 * sgv;
            shp.v2 = shf.v2 * sgv;
            const float64_pair_t shb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp));
            float64_pair_t ytot;
            ytot.v1 = a0 + shb.v1;
            ytot.v2 = a1 + shb.v2;
            const float64_pair_t ybf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(ytot));

            for (int s = 0; s < 4; ++s) {
                int5 hc = {s * H + col, t, 0, 0, 0};
                const float64_pair_t hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h));
                const float64 wi = inj_v[s];
                float64_pair_t prod;
                prod.v1 = ybf.v1 * wi;
                prod.v2 = ybf.v2 * wi;
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(prod));
                float64_pair_t out_f;
                out_f.v1 = hf.v1 + pb.v1;
                out_f.v2 = hf.v2 + pb.v2;
                v_bf16_st_tnsr(hc, h_out, v_convert_f32_to_bf16_all_b(out_f));
            }
        }
    }
}
