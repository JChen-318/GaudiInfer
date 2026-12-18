// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused MQA QKV FP8-Rescale + Contiguous Q Pack + KV Commit + Indexer-K LayerNorm+Commit!
// Replaces 3 separate stages (m5_fp8_rescale_bf16[qkv], m5_layernorm[ikw], m5_kv_commit) AND kills 1 SOB barrier,
// while packing contiguous Q [4096, T] so T=4 Verify uses ONE v4_mqa_qk instead of 4x d1_mqa_qk!
// Tensors (dim 0 fastest):
//   qkv_raw bf16 [4608, T]
//   x_sc    f32  [1, T]
//   w_sc    f32  [4608]       (pre-interleaved)
//   ikw     bf16 [132, T]
//   ik_nw   bf16 [128]
//   ik_nb   bf16 [128]
//   rows    i32  [T]
//   q_out   bf16 [4096, T]    (contiguous packed Q for d1/v4_mqa_qk!)
//   kc      bf16 [256, cap]
//   vc      bf16 [256, cap]
//   ikc     bf16 [128, cap]
// Scalar param (SRF 0): idx_eps (float, 1e-6f).
// Index space: [T * 37] (v=0..31: Q->q_out; v=32..33: K->kc; v=34..35: V->vc; v=36: LayerNorm(ikw)->ikc).
#include "m5_math_gaudi2.h"

void main(tensor qkv_raw, tensor x_sc, tensor w_sc, tensor ikw, tensor ik_nw, tensor ik_nb,
          tensor rows, tensor q_out, tensor kc, tensor vc, tensor ikc, float idx_eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NV = 37;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / NV;
        const int v = wi - t * NV;

        if (v < 36) {
            const int d = v << 7;
            int5 xc = {0, t, 0, 0, 0};
            const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
            int5 rc = {d, t, 0, 0, 0};
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, qkv_raw, SW_L0CS));
            int5 w0 = {d, 0, 0, 0, 0}, w1 = {d + 64, 0, 0, 0, 0};
            float64_pair_t op;
            op.v1 = (rf.v1 * xs) * v_f32_ld_tnsr_b(w0, w_sc, SW_L0CS);
            op.v2 = (rf.v2 * xs) * v_f32_ld_tnsr_b(w1, w_sc, SW_L0CS);
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(op);

            if (v < 32) {
                v_bf16_st_tnsr(rc, q_out, ob);
            } else {
                int5 rrc = {t, 0, 0, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(rrc, rows));
                if (r >= 0) {
                    if (v < 34) {
                        int5 dst = {(v - 32) << 7, r, 0, 0, 0};
                        v_bf16_st_tnsr(dst, kc, ob);
                    } else {
                        int5 dst = {(v - 34) << 7, r, 0, 0, 0};
                        v_bf16_st_tnsr(dst, vc, ob);
                    }
                }
            }
        } else {
            // v == 36: LayerNorm(ikw[0..127, t]) -> ikc[0..127, rows[t]]
            int5 rrc = {t, 0, 0, 0, 0};
            const int r = s_i32_ld_g((__global__ int*)gen_addr(rrc, rows));
            if (r >= 0) {
                int5 ic = {0, t, 0, 0, 0}, wc = {0, 0, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, ikw, SW_L0CS));
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, ik_nw, SW_L0CS));
                const float64_pair_t bf_v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, ik_nb, SW_L0CS));
                const float64 mean = m5_r_sum64(xf.v1 + xf.v2) * (1.0f / 128.0f);
                const float64 d1 = xf.v1 - mean, d2 = xf.v2 - mean;
                const float64 istd = m5_rsqrt64(m5_r_sum64(v_f32_mac_b(d1, d1, d2 * d2)) * (1.0f / 128.0f) + idx_eps);
                float64_pair_t op;
                op.v1 = v_f32_mac_b(d1 * istd, wf.v1, bf_v.v1);
                op.v2 = v_f32_mac_b(d2 * istd, wf.v2, bf_v.v2);
                int5 dst = {0, r, 0, 0, 0};
                v_bf16_st_tnsr(dst, ikc, v_convert_f32_to_bf16_all_b(op));
            }
        }
    }
}
