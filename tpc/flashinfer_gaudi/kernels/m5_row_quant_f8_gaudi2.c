// SPDX-License-Identifier: Apache-2.0
// Mistral 5 universal per-row dynamic BF16 -> FP8 E4M3 (fp8_143) quantizer (LUT-free, VLM-cached).
// Used both for online activation quantization [K, M] and startup dense weight quantization [K, N].
// Tensors (dim 0 fastest):
//   x      bf16 [K, M]   (K % 64 == 0)
//   q      f8   [K, M]
//   scales f32  [1, M]   (scale[m] = (max(|x[:, m]|) + 1e-8f) / 240.0f)
// Index space: [M]. Params: none.
#include "m5_math_gaudi2.h"

#define M5_RQ_MAX_VECS 100  // 100 x 128 = 12800 bf16 = 25.6 KiB VLM
__local__ bfloat128 m5_rq_vlm[M5_RQ_MAX_VECS];

void main(tensor x, tensor q, tensor scales)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(x, 0);
    const int nvec = (K + 127) >> 7;
    const int full256 = K >> 8;
    const int rem = K & 255;

    #pragma loop_unroll(1)
    for (int m = start[0]; m < end[0]; ++m) {
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
        if (nvec <= M5_RQ_MAX_VECS) {
            int v = 0;
            #pragma loop_unroll(1)
            for (; v + 1 < nvec; v += 2) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                int5 c1 = {(v + 1) << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                const bfloat128 b = v_bf16_ld_tnsr_b(c1, x, SW_L0CS);
                m5_rq_vlm[v] = a;
                m5_rq_vlm[v + 1] = b;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b));
            }
            if (v < nvec) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                m5_rq_vlm[v] = a;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
            }
        } else {
            for (int v = 0; v < nvec; ++v) {
                int5 c0 = {v << 7, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS);
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
            }
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2));
        const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_v = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 sc_c = {0, m, 0, 0, 0};
        v_f32_st_tnsr(sc_c, scales, sc_v);

        if (nvec <= M5_RQ_MAX_VECS) {
            #pragma loop_unroll(1)
            for (int p = 0; p < full256; ++p) {
                int5 oc = {p << 8, m, 0, 0, 0};
                v_f8_st_tnsr(oc, q, m5_pack_f8_pair256(m5_rq_vlm[p * 2] * inv_b, m5_rq_vlm[p * 2 + 1] * inv_b));
            }
            if (rem > 0) {
                int5 oc = {full256 << 8, m, 0, 0, 0};
                if (rem <= 128) {
                    v_f8_st_tnsr_partial(oc, q, m5_pack_f8_lo128(m5_rq_vlm[full256 * 2] * inv_b), rem - 1, 0);
                } else {
                    v_f8_st_tnsr_partial(oc, q, m5_pack_f8_pair256(m5_rq_vlm[full256 * 2] * inv_b, m5_rq_vlm[full256 * 2 + 1] * inv_b), rem - 1, 0);
                }
            }
        } else {
            for (int p = 0; p < full256; ++p) {
                int5 c0 = {p << 8, m, 0, 0, 0};
                int5 c1 = {(p << 8) + 128, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(c0, x, SW_L0CS) * inv_b;
                const bfloat128 b = v_bf16_ld_tnsr_b(c1, x, SW_L0CS) * inv_b;
                v_f8_st_tnsr(c0, q, m5_pack_f8_pair256(a, b));
            }
            if (rem > 0) {
                int5 oc = {full256 << 8, m, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(oc, x, SW_L0CS) * inv_b;
                if (rem <= 128) {
                    v_f8_st_tnsr_partial(oc, q, m5_pack_f8_lo128(a), rem - 1, 0);
                } else {
                    int5 oc1 = {(full256 << 8) + 128, m, 0, 0, 0};
                    const bfloat128 b = v_bf16_ld_tnsr_b(oc1, x, SW_L0CS) * inv_b;
                    v_f8_st_tnsr_partial(oc, q, m5_pack_f8_pair256(a, b), rem - 1, 0);
                }
            }
        }
    }
}
