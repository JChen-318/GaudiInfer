// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Fused FP8-Rescale(qkvz[12288]) + GDN Causal Depthwise Conv1d(k=4, C=8192) + SiLU + State Shift!
// Eliminates ALL 30 standalone q4e_fp8_rescale_bf16(12288) launches + 30 SOB handoffs at T=1 (bit-identical to rescale + conv_step!).
// Tensors (dim 0 fastest):
//   qkvz      bf16 [12288, 1]  (in-place rescale of z=[8192..12287] for gdn_ssm_sig!)
//   x_scale   f32  [64, 1]
//   w_sint    f32  [12288]     (interleaved F32 per-channel weight scales)
//   state_in  bf16 [8192, 3]
//   conv_w    bf16 [8192, 4]
//   qkv_c     bf16 [8192, 1]
//   state_out bf16 [8192, 3]
// Index space: [96] (64 conv chunks [0..63] + 32 z-rescale chunks [64..95] across 24 TPCs = exact 4 chunks/TPC!). Params: none.
#include "ink_math_gaudi2.h"

void main(tensor qkvz, tensor x_scale, tensor w_sint, tensor state_in, tensor conv_w, tensor qkv_c, tensor state_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int Cg_nc  = get_dim_size(qkv_c, 0) >> 7;  // 64 (8192 / 128) or 80 (10240 / 128)

    int5 xsc = {0, 0, 0, 0, 0};
    const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xsc, x_scale));

    #pragma loop_unroll(1)
    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 xc  = {col, 0, 0, 0, 0};
        int5 w0c = {col, 0, 0, 0, 0}, w1c = {col + 64, 0, 0, 0, 0};
        const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, qkvz, SW_L0CS));
        const float64 ws0 = v_f32_ld_tnsr_b(w0c, w_sint, SW_L0CS);
        const float64 ws1 = v_f32_ld_tnsr_b(w1c, w_sint, SW_L0CS);
        float64_pair_t rf;
        rf.v1 = yf.v1 * (ws0 * xs);
        rf.v2 = yf.v2 * (ws1 * xs);
        const bfloat128 cur = v_convert_f32_to_bf16_all_b(rf);

        if (cg >= Cg_nc) {
            v_bf16_st_tnsr(xc, qkvz, cur);
            continue;
        }

        int5 wc = {col, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 1;
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 2;
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 3;
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));

        int5 sc = {col, 0, 0, 0, 0};
        const bfloat128 h0 = v_bf16_ld_tnsr_b(sc, state_in);
        sc[1] = 1;
        const bfloat128 h1 = v_bf16_ld_tnsr_b(sc, state_in);
        sc[1] = 2;
        const bfloat128 h2 = v_bf16_ld_tnsr_b(sc, state_in);

        sc[1] = 0; v_bf16_st_tnsr(sc, state_out, h1);
        sc[1] = 1; v_bf16_st_tnsr(sc, state_out, h2);
        sc[1] = 2; v_bf16_st_tnsr(sc, state_out, cur);

        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(h0);
        const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(h1);
        const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(h2);
        const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(cur);

        float64_pair_t o;
        o.v1 = v_f32_mac_b(s3.v1, w3.v1, v_f32_mac_b(s2.v1, w2.v1, v_f32_mac_b(s1.v1, w1.v1, s0.v1 * w0.v1)));
        o.v2 = v_f32_mac_b(s3.v2, w3.v2, v_f32_mac_b(s2.v2, w2.v2, v_f32_mac_b(s1.v2, w1.v2, s0.v2 * w0.v2)));
        o.v1 = o.v1 * ink_sigmoid(o.v1);
        o.v2 = o.v2 * ink_sigmoid(o.v2);
        v_bf16_st_tnsr(xc, qkv_c, v_convert_f32_to_bf16_all_b(o));
    }
}
