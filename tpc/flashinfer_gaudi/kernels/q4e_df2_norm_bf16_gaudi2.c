// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 standard 1-centered RMSNorm (LUT-free, Direct & Synapse safe):
//   out = bf16(x_f32 * rsqrt(mean(x_f32^2) + eps)) * w_bf16
// Matches vLLM/PyTorch RMSNorm used by DFlash2DraftModel (hidden_norm, input_layernorm, post_attention_layernorm, norm).
// Tensors (dim 0 fastest): x bf16 [H=2560, T], w bf16 [H=2560], out bf16 [H=2560, T].
// Index space: [T]. Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define DF2_MAX_NVEC 20
__local__ bfloat128 df2_xv[DF2_MAX_NVEC];

void main(tensor x, tensor w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const int nvec = H >> 7;
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        float128 s0 = {0}, s1 = {0};
        int5 xc = {0, t, 0, 0, 0};
        int v = 0;
        for (; v + 1 < nvec; v += 2) {
            xc[0] = v << 7;
            const bfloat128 a = v_bf16_ld_tnsr_b(xc, x);
            xc[0] = (v + 1) << 7;
            const bfloat128 b = v_bf16_ld_tnsr_b(xc, x);
            df2_xv[v] = a;
            df2_xv[v + 1] = b;
            s0 = v_bf16_mac_acc32_b(a, a, s0, 0);
            s1 = v_bf16_mac_acc32_b(b, b, s1, 0);
        }
        if (v < nvec) {
            xc[0] = v << 7;
            const bfloat128 a = v_bf16_ld_tnsr_b(xc, x);
            df2_xv[v] = a;
            s0 = v_bf16_mac_acc32_b(a, a, s0, 0);
        }
        const float64 r = positive_rsqrt(row_sum((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) * inv_h + eps);
        for (int i = 0; i < nvec; ++i) {
            const int col = i << 7;
            int5 wc = {col, 0, 0, 0, 0};
            const bfloat128 wb = v_bf16_ld_tnsr_b(wc, w);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(df2_xv[i]);
            float64_pair_t nrm;
            nrm.v1 = xf.v1 * r;
            nrm.v2 = xf.v2 * r;
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(nrm);
            int5 oc = {col, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_bf16_mul_b(nb, wb));
        }
    }
}
