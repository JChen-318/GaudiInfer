// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL VLM-Cached Scaled Causal/Unmasked MQA Softmax (D=256 -> scale=0.0625, LUT-free).
// Caches exp(x - rmax) in 8 KiB VLM (for S <= 2048) -> eliminates Pass 3's duplicate exp() + SRAM reloads!
// Tensors (dim 0 fastest):
//   scores bf16 [S, 16*T]    (S <= 2048)
//   pos0   i32  [1]
//   probs  bf16 [S, 16*T]    (may alias scores in-place!)
// Scalar params: scale (float, 0.0625f), is_causal (int: 1=mask j > pos0 + row/16, 0=unmasked top-2048).
// Index space: [16*T].
#include "m5_math_gaudi2.h"

__local__ float64 m5_sm_exp[32];  // up to S=2048 (32 x 64 floats = 8 KiB VLM)

void main(tensor scores, tensor pos0, tensor probs, float scale, int is_causal)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(scores, 0);
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 even_off = lanes << 1;
    const int64 odd_off  = even_off + 1;
    const float64 vsc = (float64)scale;
    const float64 neg_inf = (float64)(-1.0e30f);

    for (int row = start[0]; row < end[0]; ++row) {
        const int t = row >> 4;  // row / 16
        const int caus_lim = p0 + t + 1;
        const int lim = is_causal ? caus_lim : (caus_lim < S ? caus_lim : S);
        const int do_mask = (lim < S) ? 1 : 0;

        // Pass 1: find row max (skip completely-masked tail blocks!)
        float64 vmax = neg_inf;
        for (int j = 0; j < S; j += 128) {
            if (do_mask && j >= lim) break;
            int5 c = {j, row, 0, 0, 0};
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, scores, SW_L0CS));
            float64 a1 = f.v1 * vsc;
            float64 a2 = f.v2 * vsc;
            if (do_mask && j + 128 > lim) {
                a1 = v_f32_sel_less_i32_b(even_off + j, lim, a1, neg_inf);
                a2 = v_f32_sel_less_i32_b(odd_off  + j, lim, a2, neg_inf);
            }
            vmax = v_f32_max_b(vmax, v_f32_max_b(a1, a2));
        }
        const float64 rmax = m5_r_max64(vmax);

        // Pass 2: compute exp(x - rmax) ONCE and cache in VLM (zero tail blocks directly!)
        float64 vsum = 0.0f;
        int n_active = 0;
        for (int j = 0; j < S; j += 128) {
            if (do_mask && j >= lim) break;
            int5 c = {j, row, 0, 0, 0};
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, scores, SW_L0CS));
            float64 e1 = ink_exp(f.v1 * vsc - rmax);
            float64 e2 = ink_exp(f.v2 * vsc - rmax);
            if (do_mask && j + 128 > lim) {
                e1 = v_f32_sel_less_i32_b(even_off + j, lim, e1, 0.0f);
                e2 = v_f32_sel_less_i32_b(odd_off  + j, lim, e2, 0.0f);
            }
            m5_sm_exp[n_active * 2 + 0] = e1;
            m5_sm_exp[n_active * 2 + 1] = e2;
            vsum = vsum + e1 + e2;
            ++n_active;
        }
        const float64 inv_sum = m5_recip64(m5_r_sum64(vsum) + 1.0e-30f);

        // Pass 3: normalize from VLM and store BF16 probabilities
        for (int b = 0; b < n_active; ++b) {
            float64_pair_t op;
            op.v1 = m5_sm_exp[b * 2 + 0] * inv_sum;
            op.v2 = m5_sm_exp[b * 2 + 1] * inv_sum;
            int5 c = {b << 7, row, 0, 0, 0};
            v_bf16_st_tnsr(c, probs, v_convert_f32_to_bf16_all_b(op));
        }
        const bfloat128 zb = (bfloat128)0;
        for (int j = n_active << 7; j < S; j += 128) {
            int5 c = {j, row, 0, 0, 0};
            v_bf16_st_tnsr(c, probs, zb);
        }
    }
}
