// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Clamped Squared-ReLU: relu(bf16(scale * tanh(x / scale)))^2 (LUT-free).
// Tensors (dim 0 fastest): x bf16 [N, T], y bf16 [N, T] (N % 128 == 0).
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [N/128, T].
#include "m5_math_gaudi2.h"

void main(tensor x, tensor y, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float inv_scale = ink_srecip(clamp_scale);

    for (int t = start[1]; t < end[1]; ++t) {
        for (int b = start[0]; b < end[0]; ++b) {
            int5 c = {b << 7, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, x));
            float64_pair_t op;
            op.v1 = m5_clamped_relu2(xf.v1, clamp_scale, inv_scale);
            op.v2 = m5_clamped_relu2(xf.v2, clamp_scale, inv_scale);
            v_bf16_st_tnsr(c, y, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
