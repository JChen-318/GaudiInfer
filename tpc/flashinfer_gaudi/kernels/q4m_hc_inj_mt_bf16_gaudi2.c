// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Multi-TPC HC Injection Projection: inj_raw [128, V] = hn [8192, V] @ inj_w [8192, 4].
// 1 TPC per token (grid = {V}): writes 1 full 256B cache-line-aligned vector per token -> ZERO SRAM RMW races,
// 8x faster on V=8 & 16x faster on V=16 -> 100% hidden behind mme:hc_down_f8!
// Tensors (dim 0 fastest):
//   hn      bf16 [HC_H, V]
//   inj_w   bf16 [HC_H, 4]
//   inj_raw bf16 [128, V]     (lanes 0..3 hold the 4 HC injection logits per token; 256B aligned per token!)
// Index space: [V]. Params: none.
#include "norm_math_gaudi2.h"

void main(tensor hn, tensor inj_w, tensor inj_raw)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NV     = get_dim_size(hn, 0) >> 7;  // 64 (HC_H = 8192)
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int t = start[0]; t < end[0]; ++t) {
        float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        float128 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            const int c0 = v << 7, c1 = c0 + 128;
            int5 xc0 = {c0, t, 0, 0, 0}, xc1 = {c1, t, 0, 0, 0};
            const bfloat128 x0 = v_bf16_ld_tnsr_b(xc0, hn, SW_L0CS);
            const bfloat128 x1 = v_bf16_ld_tnsr_b(xc1, hn, SW_L0CS);
            int5 w0a = {c0, 0, 0, 0, 0}, w1a = {c0, 1, 0, 0, 0}, w2a = {c0, 2, 0, 0, 0}, w3a = {c0, 3, 0, 0, 0};
            int5 w0b = {c1, 0, 0, 0, 0}, w1b = {c1, 1, 0, 0, 0}, w2b = {c1, 2, 0, 0, 0}, w3b = {c1, 3, 0, 0, 0};
            a0 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w0a, inj_w), a0, 0);
            b0 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w0b, inj_w), b0, 0);
            a1 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w1a, inj_w), a1, 0);
            b1 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w1b, inj_w), b1, 0);
            a2 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w2a, inj_w), a2, 0);
            b2 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w2b, inj_w), b2, 0);
            a3 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w3a, inj_w), a3, 0);
            b3 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w3b, inj_w), b3, 0);
        }
        const float64 s0 = row_sum((a0.v1 + b0.v1) + (a0.v2 + b0.v2));
        const float64 s1 = row_sum((a1.v1 + b1.v1) + (a1.v2 + b1.v2));
        const float64 s2 = row_sum((a2.v1 + b2.v1) + (a2.v2 + b2.v2));
        const float64 s3 = row_sum((a3.v1 + b3.v1) + (a3.v2 + b3.v2));
        float64 ev = v_f32_sel_eq_i32_b(ilanes, 0, s0, 0.0f);
        float64 od = v_f32_sel_eq_i32_b(ilanes, 0, s1, 0.0f);
        ev = v_f32_sel_eq_i32_b(ilanes, 1, s2, ev);
        od = v_f32_sel_eq_i32_b(ilanes, 1, s3, od);
        float64_pair_t p = {ev, od};
        int5 oc = {0, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, inj_raw, v_convert_f32_to_bf16_all_b(p));
    }
}
