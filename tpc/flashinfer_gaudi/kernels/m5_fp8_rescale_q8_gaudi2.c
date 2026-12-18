// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused FP8-GEMM Rescale + Per-256-Element Dynamic FP8 E4M3 Quantization.
// Replaces m5_fp8_rescale_bf16(lat) for FP8-MAC MXFP4 MoE (K=768 -> 3 groups of 256 per token!).
// Tensors (dim 0 fastest):
//   raw    bf16 [L=768, T]
//   x_sc   f32  [1, T]
//   w_sc   f32  [L=768]         (pre-interleaved [even 64, odd 64] per 128)
//   out_f8 f8   [L=768, T]       (natural linear order)
//   out_sc f32  [64, L/256=3, T] (1 exclusive 256-byte cache line per group -> ZERO cross-TPC false sharing!)
// Index space: [(L / 256) * T]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor raw, tensor x_sc, tensor w_sc, tensor out_f8, tensor out_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(raw, 0) >> 8;  // 768 / 256 = 3

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / NG;
        const int g = wi - t * NG;
        const int d0 = g << 8;
        const int d1 = d0 + 128;

        int5 xc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));

        int5 r0 = {d0, t, 0, 0, 0}, r1 = {d1, t, 0, 0, 0};
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(r0, raw, SW_L0CS));
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(r1, raw, SW_L0CS));

        int5 w0 = {d0, 0, 0, 0, 0}, w1 = {d0 + 64, 0, 0, 0, 0};
        int5 w2 = {d1, 0, 0, 0, 0}, w3 = {d1 + 64, 0, 0, 0, 0};
        float64_pair_t p0, p1;
        p0.v1 = (f0.v1 * xs) * v_f32_ld_tnsr_b(w0, w_sc, SW_L0CS);
        p0.v2 = (f0.v2 * xs) * v_f32_ld_tnsr_b(w1, w_sc, SW_L0CS);
        p1.v1 = (f1.v1 * xs) * v_f32_ld_tnsr_b(w2, w_sc, SW_L0CS);
        p1.v2 = (f1.v2 * xs) * v_f32_ld_tnsr_b(w3, w_sc, SW_L0CS);

        const bfloat128 b0 = v_convert_f32_to_bf16_all_b(p0);
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b(p1);
        const float64_pair_t m0 = v_convert_bf16_to_f32_all_b(b0);
        const float64_pair_t m1 = v_convert_bf16_to_f32_all_b(b1);

        const float64 mx = v_f32_max_b(v_f32_max_b(v_f32_abs_b(m0.v1), v_f32_abs_b(m0.v2)),
                                       v_f32_max_b(v_f32_abs_b(m1.v1), v_f32_abs_b(m1.v2)));
        const float64 rmax = m5_r_max64(mx);
        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);

        int5 scc = {0, g, t, 0, 0};
        v_f32_st_tnsr(scc, out_sc, sc_v);

        float64_pair_t q0, q1;
        q0.v1 = m0.v1 * inv_s; q0.v2 = m0.v2 * inv_s;
        q1.v1 = m1.v1 * inv_s; q1.v2 = m1.v2 * inv_s;
        v_f8_st_tnsr(r0, out_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                    v_convert_f32_to_bf16_all_b(q1)));
    }
}
