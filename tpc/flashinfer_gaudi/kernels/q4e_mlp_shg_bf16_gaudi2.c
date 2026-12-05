// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct MLP shared-expert gate projection on TPC: sh_gate [T] = x_in [2560, T] @ w [2560, 1] (LUT-free).
// Preloads w (5 KiB = 20 bfloat128 vectors) into VLM ONCE per TPC and processes 128-token blocks (256 bytes)
// so every TPC issues ONE 256-byte-aligned vector store -> ZERO RMW/alignment races!
// Tensors (dim 0 fastest):
//   x_in    bf16 [2560, T]
//   w       bf16 [2560, 1]
//   sh_gate bf16 [T]           (flat contiguous [1, T])
// Index space: [(T + 127) / 128]. Params: none.
#include "norm_math_gaudi2.h"

__local__ bfloat128 shg_w[20];

void main(tensor x_in, tensor w, tensor sh_gate)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NV = get_dim_size(x_in, 0) >> 7;  // 20
    const int T  = get_dim_size(x_in, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int v = 0; v < NV; ++v) {
        int5 wc = {v << 7, 0, 0, 0, 0};
        shg_w[v] = v_bf16_ld_tnsr_b(wc, w);
    }

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int t0 = blk << 7;
        int nt = T - t0;
        if (nt > 128) nt = 128;
        if (nt <= 0) continue;

        float64 ev = 0.0f, od = 0.0f;
        int k = 0;
        for (; k + 1 < nt; k += 2) {
            const int t = t0 + k;
            float128 a0 = {0}, a1 = {0}, b0 = {0}, b1 = {0};
            for (int v = 0; v < NV; v += 2) {
                int5 c0a = {v << 7,       t,     0, 0, 0}, c0b = {(v + 1) << 7, t,     0, 0, 0};
                int5 c1a = {v << 7,       t + 1, 0, 0, 0}, c1b = {(v + 1) << 7, t + 1, 0, 0, 0};
                const bfloat128 w0 = shg_w[v], w1 = shg_w[v + 1];
                a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c0a, x_in, SW_L0CS), w0, a0, 0);
                b0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c1a, x_in, SW_L0CS), w0, b0, 0);
                a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c0b, x_in, SW_L0CS), w1, a1, 0);
                b1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c1b, x_in, SW_L0CS), w1, b1, 0);
            }
            const int lane = k >> 1;
            ev = v_f32_sel_eq_i32_b(ilanes, lane, row_sum((a0.v1 + a0.v2) + (a1.v1 + a1.v2)), ev);
            od = v_f32_sel_eq_i32_b(ilanes, lane, row_sum((b0.v1 + b0.v2) + (b1.v1 + b1.v2)), od);
        }
        if (k < nt) {
            const int t = t0 + k;
            float128 a0 = {0}, a1 = {0};
            for (int v = 0; v < NV; v += 2) {
                int5 c0a = {v << 7,       t, 0, 0, 0}, c0b = {(v + 1) << 7, t, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c0a, x_in, SW_L0CS), shg_w[v],     a0, 0);
                a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(c0b, x_in, SW_L0CS), shg_w[v + 1], a1, 0);
            }
            ev = v_f32_sel_eq_i32_b(ilanes, k >> 1, row_sum((a0.v1 + a0.v2) + (a1.v1 + a1.v2)), ev);
        }

        float64_pair_t p;
        p.v1 = ev; p.v2 = od;
        const bfloat128 out_v = v_convert_f32_to_bf16_all_b(p);
        int5 oc = {blk << 7, 0, 0, 0, 0};
        if (nt == 128) {
            v_bf16_st_tnsr(oc, sh_gate, out_v);
        } else {
            v_bf16_st_tnsr_partial(oc, sh_gate, out_v, nt - 1, 0);
        }
    }
}
