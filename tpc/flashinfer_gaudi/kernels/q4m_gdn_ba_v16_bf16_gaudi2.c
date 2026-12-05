// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct GDN beta/alpha projection on TPC: ba [64*T] = x_in [2048, T] @ w [2048, 64] (LUT-free).
// Runs 100% OVERLAPPED with gdn_qkvz_f8 on MME!
// Supports T=1 (1 TPC, partial 63) and even T=2,4,8,16 (T/2 TPCs, 2 tokens = 128 bf16 = 1 aligned 256B store!).
// Tensors (dim 0 fastest):
//   x_in bf16 [2048, T]
//   w    bf16 [2048, 64]
//   ba   bf16 [64 * T]     (flat contiguous [64, T])
// Index space: [(T + 1) / 2]. Params: none.
#include "norm_math_gaudi2.h"

__local__ bfloat128 q4ba_x[2][16];

void main(tensor x_in, tensor w, tensor ba)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NV     = get_dim_size(x_in, 0) >> 7;  // 16
    const int T      = get_dim_size(x_in, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int t0 = blk << 1;
        const int has1 = (t0 + 1 < T);
        for (int v = 0; v < NV; ++v) {
            int5 xc0 = {v << 7, t0, 0, 0, 0};
            q4ba_x[0][v] = v_bf16_ld_tnsr_b(xc0, x_in, SW_L0CS);
            if (has1) {
                int5 xc1 = {v << 7, t0 + 1, 0, 0, 0};
                q4ba_x[1][v] = v_bf16_ld_tnsr_b(xc1, x_in, SW_L0CS);
            }
        }

        float64 ev = 0.0f, od = 0.0f;
        #pragma loop_unroll(1)
        for (int o = 0; o < 64; o += 2) {
            float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int col = v << 7;
                int5 w0c = {col, o, 0, 0, 0}, w1c = {col, o + 1, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(w0c, w, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b(w1c, w, SW_L0CS);
                const bfloat128 x0 = q4ba_x[0][v];
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, 0);
                b0 = v_bf16_mac_acc32_b(x0, w1, b0, 0);
                if (has1) {
                    const bfloat128 x1 = q4ba_x[1][v];
                    a1 = v_bf16_mac_acc32_b(x1, w0, a1, 0);
                    b1 = v_bf16_mac_acc32_b(x1, w1, b1, 0);
                }
            }
            const int p = o >> 1;  // 0..31
            ev = v_f32_sel_eq_i32_b(ilanes, p, row_sum(a0.v1 + a0.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, p, row_sum(b0.v1 + b0.v2), od);
            if (has1) {
                ev = v_f32_sel_eq_i32_b(ilanes, 32 + p, row_sum(a1.v1 + a1.v2), ev);
                od = v_f32_sel_eq_i32_b(ilanes, 32 + p, row_sum(b1.v1 + b1.v2), od);
            }
        }

        float64_pair_t pr = {ev, od};
        int5 oc = {blk << 7, 0, 0, 0, 0};
        if (has1) {
            v_bf16_st_tnsr(oc, ba, v_convert_f32_to_bf16_all_b(pr));
        } else {
            v_bf16_st_tnsr_partial(oc, ba, v_convert_f32_to_bf16_all_b(pr), 63, 0);
        }
    }
}
