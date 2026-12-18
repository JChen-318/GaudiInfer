// SPDX-License-Identifier: Apache-2.0
// Mistral 5 LUT-free F32 LayerNorm (with weight + bias) for DSA Indexer q_input_norm (3072) and k_norm (128).
// Reads the leading D = get_dim_size(y, 0) elements from x [D_in, T] (so k_norm reads directly from ikw [132, T]!).
// Tensors (dim 0 fastest):
//   x  bf16 [D_in, T]   (D_in >= D, D % 128 == 0, D <= 4096)
//   w  bf16 [D]
//   b  bf16 [D]
//   y  bf16 [D, T]
// Scalar param (SRF 0): eps (float, 1e-6f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 ln_buf[32];

void main(tensor x, tensor w, tensor b, tensor y, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(y, 0);
    const int NB = D >> 7;
    const float inv_d = ink_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 s1 = 0.0f;
        for (int blk = 0; blk < NB; ++blk) {
            int5 xc = {blk << 7, t, 0, 0, 0};
            const bfloat128 xb = v_bf16_ld_tnsr_b(xc, x);
            ln_buf[blk] = xb;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            s1 += xf.v1 + xf.v2;
        }
        const float64 mean = m5_r_sum64(s1) * inv_d;

        float64 sq = 0.0f;
        for (int blk = 0; blk < NB; ++blk) {
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(ln_buf[blk]);
            const float64 d1 = xf.v1 - mean;
            const float64 d2 = xf.v2 - mean;
            sq = v_f32_mac_b(d1, d1, sq);
            sq = v_f32_mac_b(d2, d2, sq);
        }
        const float64 inv_std = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);

        for (int blk = 0; blk < NB; ++blk) {
            const int d = blk << 7;
            int5 pc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc, w));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc, b));
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(ln_buf[blk]);
            float64_pair_t op;
            op.v1 = v_f32_mac_b((xf.v1 - mean) * inv_std, wf.v1, bf.v1);
            op.v2 = v_f32_mac_b((xf.v2 - mean) * inv_std, wf.v2, bf.v2);
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
