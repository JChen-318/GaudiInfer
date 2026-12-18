// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Fast 24-TPC Sparse-MQA Top-K Additive Mask Builder (replaces slow Synapse o.topk + m5_mqa_mask!).
// Directly finds the top-K causal indexer scores per row via pure 64-lane SIMD vector binary search in VLM
// (up to S=16384 in 64 KiB VLM, automatic L2 fallback for S>16384), writing mask[j, t] in {0.0, -1e30}.
// Tensors (dim 0 fastest):
//   isc   f32  [S, T]    (causal scores; future positions j >= pos0 + t + 1 already -1e30f)
//   pos0  i32  [1]
//   mask  bf16 [S, T]    (S % 128 == 0)
// Scalar param (SRF 0): topk (i32, 2048).
// Index space: [T].
#include "m5_math_gaudi2.h"

#define M5_SM_MAX_VECS 256  // 256 x 64 f32 = 64 KiB VLM -> covers S <= 16384 in pure on-core VLM!
__local__ float64 m5_sm_vlm[M5_SM_MAX_VECS];

void main(tensor isc, tensor pos0, tensor mask, int topk)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(mask, 0);
    const int nv = S >> 6;  // S / 64 (even since S % 128 == 0)
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes64 = (int64)read_lane_id_4b_b();
    const ushort128 lanes128 = read_lane_id_2b_b();
    const bfloat128 zero_b = (bfloat128)0;
    const bfloat128 neg_b  = (bfloat128)(bf16)(-1.0e30f);
    const float64 vktop = (float64)(float)topk;

    for (int t = start[0]; t < end[0]; ++t) {
        const int L = p0 + t + 1;
        const int lim = L < S ? (L > 0 ? L : 0) : S;

        // Fast path: all causal positions fit inside topk -> exact dense causal mask!
        if (lim <= topk) {
            const int full = lim & ~127;
            for (int s = 0; s < full; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, zero_b);
            }
            int s_next = full;
            const int rest = lim - full;
            if (rest > 0) {
                int5 mc = {full, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, v_bf16_sel_less_u16_b(lanes128, (unsigned short)rest, zero_b, neg_b));
                s_next += 128;
            }
            for (int s = s_next; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg_b);
            }
            continue;
        }

        const int use_vlm = (nv <= M5_SM_MAX_VECS) ? 1 : 0;
        const int nv_lim = (lim + 63) >> 6;

        // Pass 1: cache causal scores in VLM (if S <= 16384) and find causal [min, max]
        float64 vmin = (float64)(1.0e30f);
        float64 vmax = (float64)(-1.0e30f);
        for (int v = 0; v < nv_lim; ++v) {
            const int j0 = v << 6;
            int5 sc = {j0, t, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(sc, isc, SW_L0CS);
            const int64 jidx = lanes64 + j0;
            const float64 xm = v_f32_sel_less_i32_b(jidx, lim, x, -1.0e30f);
            const float64 xlo = v_f32_sel_less_i32_b(jidx, lim, x, 1.0e30f);
            if (use_vlm) m5_sm_vlm[v] = xm;
            vmin = v_f32_min_b(vmin, xlo);
            vmax = v_f32_max_b(vmax, xm);
        }
        float64 vlo = m5_r_min64(vmin);
        float64 vhi = m5_r_max64(vmax);

        // Pass 2: 20-step pure-SIMD branchless binary search for top-K threshold
        #pragma loop_unroll(1)
        for (int it = 0; it < 20; ++it) {
            const float64 vmid = (vlo + vhi) * 0.5f;
            float64 vcnt0 = 0.0f, vcnt1 = 0.0f;
            int v = 0;
            if (use_vlm) {
                for (; v + 1 < nv_lim; v += 2) {
                    vcnt0 = vcnt0 + v_f32_sel_grt_f32_b(m5_sm_vlm[v],     vmid, 1.0f, 0.0f);
                    vcnt1 = vcnt1 + v_f32_sel_grt_f32_b(m5_sm_vlm[v + 1], vmid, 1.0f, 0.0f);
                }
                if (v < nv_lim) vcnt0 = vcnt0 + v_f32_sel_grt_f32_b(m5_sm_vlm[v], vmid, 1.0f, 0.0f);
            } else {
                for (; v < nv_lim; ++v) {
                    const int j0 = v << 6;
                    int5 sc = {j0, t, 0, 0, 0};
                    const float64 x = v_f32_sel_less_i32_b(lanes64 + j0, lim, v_f32_ld_tnsr_b(sc, isc, SW_L0CS), -1.0e30f);
                    vcnt0 = vcnt0 + v_f32_sel_grt_f32_b(x, vmid, 1.0f, 0.0f);
                }
            }
            const float64 tot = m5_r_sum64(vcnt0 + vcnt1);
            vlo = v_f32_sel_grt_f32_b(tot, vktop, vmid, vlo);
            vhi = v_f32_sel_grt_f32_b(tot, vktop, vhi, vmid);
        }

        // Count strictly greater than vhi (guaranteed <= topk), leaving rem = topk - gt for boundary ties
        float64 vgt = 0.0f;
        for (int v = 0; v < nv_lim; ++v) {
            float64 xm;
            if (use_vlm) xm = m5_sm_vlm[v];
            else {
                const int j0 = v << 6;
                int5 sc = {j0, t, 0, 0, 0};
                xm = v_f32_sel_less_i32_b(lanes64 + j0, lim, v_f32_ld_tnsr_b(sc, isc, SW_L0CS), -1.0e30f);
            }
            vgt = vgt + v_f32_sel_grt_f32_b(xm, vhi, 1.0f, 0.0f);
        }
        float64 rem = v_f32_max_b(vktop - m5_r_sum64(vgt), 0.0f);

        // Pass 3: emit BF16 mask [S, T] in 128-element vector stores
        const float64 lanes_f = v_convert_i32_to_f32_b(lanes64);
        const int nv_lim_even = (nv_lim + 1) & ~1;
        for (int v = 0; v < nv_lim_even; v += 2) {
            float64 m[2];
            for (int p = 0; p < 2; ++p) {
                const int vp = v + p;
                if (vp >= nv_lim) {
                    m[p] = (float64)(-1.0e30f);
                    continue;
                }
                const int j0 = vp << 6;
                float64 xm;
                if (use_vlm) xm = m5_sm_vlm[vp];
                else {
                    int5 sc = {j0, t, 0, 0, 0};
                    xm = v_f32_sel_less_i32_b(lanes64 + j0, lim, v_f32_ld_tnsr_b(sc, isc, SW_L0CS), -1.0e30f);
                }
                const float64 gt_m = v_f32_sel_grt_f32_b(xm, vhi, 0.0f, -1.0e30f);
                // Boundary ties: elements in [vlo, vhi] when rem > 0
                const float64 in_tie = v_f32_sel_geq_f32_b(xm, vlo, v_f32_sel_leq_f32_b(xm, vhi, 1.0f, 0.0f), 0.0f);
                const float64 tie_c = v_f32_sel_less_i32_b(lanes64 + j0, lim, in_tie, 0.0f);
                const float64 eq_tot = m5_r_sum64(tie_c);
                // Accept tie if (rem >= eq_tot) or (lanes_f < rem) when all/part tied, and causal
                const float64 allow_all = v_f32_sel_geq_f32_b(rem, eq_tot, 1.0f, 0.0f);
                const float64 allow_part = v_f32_sel_less_f32_b(lanes_f, rem, 1.0f, 0.0f);
                const float64 allow_lane = v_f32_sel_grt_f32_b(allow_all, 0.5f, 1.0f, allow_part);
                const float64 take_tie = v_f32_sel_grt_f32_b(tie_c * allow_lane, 0.5f, 0.0f, -1.0e30f);
                m[p] = v_f32_sel_less_i32_b(lanes64 + j0, lim, v_f32_max_b(gt_m, take_tie), -1.0e30f);
                rem = v_f32_max_b(rem - eq_tot, 0.0f);
            }
            int5 mc = {v << 6, t, 0, 0, 0};
            v_bf16_st_tnsr(mc, mask, m5_f32_pair_to_bf16_linear(m[0], m[1]));
        }
        for (int s = nv_lim_even << 6; s < S; s += 128) {
            int5 mc = {s, t, 0, 0, 0};
            v_bf16_st_tnsr(mc, mask, neg_b);
        }
    }
}
