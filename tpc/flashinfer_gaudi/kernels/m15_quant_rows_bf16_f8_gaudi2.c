// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 One-Shot BF16 -> FP8 E4M3 Per-Row Quantizer (e.g. lm_head [H=6656, V=202048]).
// Zero scalar stores, zero cache_flush, zero false sharing: grid [V / 64], 24 TPCs.
// Tensors (dim 0 fastest):
//   w_bf16 bf16 [H, V]   (H % 256 == 0, H / 128 <= 52, V % 64 == 0)
//   w_f8   f8   [H, V]
//   w_sc   f32  [V]      (linear per-row scale = (absmax + 1e-8) / 240.0)
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_qr_buf[52];

void main(tensor w_bf16, tensor w_f8, tensor w_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(w_bf16, 0);
    const int n128   = H >> 7;
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int v0 = blk << 6;
        float64 sc_vec = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int j = 0; j < 64; ++j) {
            const int v = v0 + j;
            float64 amax = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int g = 0; g < n128; ++g) {
                int5 ic = {g << 7, v, 0, 0, 0};
                const bfloat128 wb = v_bf16_ld_tnsr_b(ic, w_bf16, SW_L0CS);
                m15_qr_buf[g] = wb;
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(wb);
                amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(wf.v1), v_f32_abs_b(wf.v2)));
            }
            const float64 sc_v = (m5_r_max64(amax) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m5_recip64(sc_v);
            sc_vec = v_f32_sel_eq_i32_b(lanes, j, sc_v, sc_vec);
            #pragma loop_unroll(1)
            for (int g = 0; g < n128; g += 2) {
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(m15_qr_buf[g]);
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(m15_qr_buf[g + 1]);
                float64_pair_t q0 = {y0.v1 * inv_s, y0.v2 * inv_s};
                float64_pair_t q1 = {y1.v1 * inv_s, y1.v2 * inv_s};
                int5 oc = {g << 7, v, 0, 0, 0};
                v_f8_st_tnsr(oc, w_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                          v_convert_f32_to_bf16_all_b(q1)));
            }
        }
        int5 scc = {v0, 0, 0, 0, 0};
        v_f32_st_tnsr(scc, w_sc, sc_vec);
    }
}
