// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill VLM-Cached Scaled Causal / Sparse-Tile-Causal MQA Softmax (D=256, LUT-free).
// For dense tiles (is_sparse=0): masks j >= pos0 + t_off + t + 1.
// For sparse tiles (is_sparse=1): top_idx [2048] is strictly ascending, so causal keys form a prefix
// [0..kl-1] found in <= QT scalar steps from the tail -> zero extra vector loads in Pass 1/2!
//
// Tensors (dim 0 fastest):
//   scores  bf16 [S, 16*QT]    (S <= 2048, QT in {16, 32})
//   pos0    i32  [1]
//   top_idx i32  [2048]        (only read when is_sparse != 0; strictly ascending)
//   probs   bf16 [S, 16*QT]    (may alias scores in-place!)
// Scalar params:
//   SRF 0: scale     (float, 0.0625f)
//   SRF 1: t_off     (int, starting token offset of tile within chunk)
//   SRF 2: is_sparse (int, 0=dense causal, 1=sparse causal via top_idx)
// Index space: [16*QT].
#include "m5_math_gaudi2.h"

__local__ float64 m5_pfsm_exp[32];  // up to S=2048 (8 KiB VLM)

void main(tensor scores, tensor pos0, tensor top_idx, tensor probs, float scale, int t_off, int is_sparse)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S      = get_dim_size(scores, 0);
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes    = (int64)read_lane_id_4b_b();
    const int64 even_off = lanes << 1;
    const int64 odd_off  = even_off + 1;
    const float64 vsc    = (float64)scale;
    const float64 neg_inf = (float64)(-1.0e30f);

    int cached_t = -1;
    int cached_lim = S;

    for (int row = start[0]; row < end[0]; ++row) {
        const int t = row >> 4;
        int lim = cached_lim;
        if (t != cached_t) {
            cached_t = t;
            const int caus_lim = p0 + t_off + t + 1;
            if (is_sparse) {
                int kl = S;
                while (kl > 0) {
                    int5 tc = {kl - 1, 0, 0, 0, 0};
                    if (s_i32_ld_g((__global__ int*)gen_addr(tc, top_idx)) < caus_lim) break;
                    --kl;
                }
                lim = kl;
            } else {
                lim = (caus_lim < S) ? caus_lim : S;
            }
            cached_lim = lim;
        }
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

        // Pass 2: compute exp(x - rmax) ONCE and cache in VLM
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
            m5_pfsm_exp[n_active * 2 + 0] = e1;
            m5_pfsm_exp[n_active * 2 + 1] = e2;
            vsum = vsum + e1 + e2;
            ++n_active;
        }
        const float64 inv_sum = m5_recip64(m5_r_sum64(vsum) + 1.0e-30f);

        // Pass 3: normalize from VLM and store BF16 probabilities
        for (int b = 0; b < n_active; ++b) {
            float64_pair_t op;
            op.v1 = m5_pfsm_exp[b * 2 + 0] * inv_sum;
            op.v2 = m5_pfsm_exp[b * 2 + 1] * inv_sum;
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
