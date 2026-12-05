// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct GDN beta/alpha projection on TPC: ba [96*T] = x_in [2560, T] @ w [2560, 96] (LUT-free).
// Designed to run on 2 TPCs (T=8) or 4 TPCs (T=16) 100% OVERLAPPED with v8/v16_gdn_qkvz_f8 on MME!
// Processes 4-token blocks (4 * 96 = 384 bf16 = 3 x 256B aligned vector stores -> ZERO RMW races!).
// Tensors (dim 0 fastest):
//   x_in bf16 [2560, T]
//   w    bf16 [2560, 96]
//   ba   bf16 [96 * T]      (flat contiguous [96, T])
// Index space: [T / 4]. Params: none.
#include "norm_math_gaudi2.h"

__local__ bfloat128 gdn_ba_x[4][20];

void main(tensor x_in, tensor w, tensor ba)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NV     = get_dim_size(x_in, 0) >> 7;  // 20
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int t0 = blk << 2;
        for (int q = 0; q < 4; ++q) {
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                int5 xc = {v << 7, t0 + q, 0, 0, 0};
                gdn_ba_x[q][v] = v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS);
            }
        }

        float64 ev0 = 0.0f, od0 = 0.0f;
        float64 ev1 = 0.0f, od1 = 0.0f;
        float64 ev2 = 0.0f, od2 = 0.0f;

        #pragma loop_unroll(1)
        for (int o = 0; o < 96; o += 2) {
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            float128 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int col = v << 7;
                int5 w0c = {col, o,     0, 0, 0};
                int5 w1c = {col, o + 1, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(w0c, w, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b(w1c, w, SW_L0CS);
                const bfloat128 x0 = gdn_ba_x[0][v];
                const bfloat128 x1 = gdn_ba_x[1][v];
                const bfloat128 x2 = gdn_ba_x[2][v];
                const bfloat128 x3 = gdn_ba_x[3][v];
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, 0); b0 = v_bf16_mac_acc32_b(x0, w1, b0, 0);
                a1 = v_bf16_mac_acc32_b(x1, w0, a1, 0); b1 = v_bf16_mac_acc32_b(x1, w1, b1, 0);
                a2 = v_bf16_mac_acc32_b(x2, w0, a2, 0); b2 = v_bf16_mac_acc32_b(x2, w1, b2, 0);
                a3 = v_bf16_mac_acc32_b(x3, w0, a3, 0); b3 = v_bf16_mac_acc32_b(x3, w1, b3, 0);
            }
            const float64 ra0 = row_sum(a0.v1 + a0.v2), rb0 = row_sum(b0.v1 + b0.v2);
            const float64 ra1 = row_sum(a1.v1 + a1.v2), rb1 = row_sum(b1.v1 + b1.v2);
            const float64 ra2 = row_sum(a2.v1 + a2.v2), rb2 = row_sum(b2.v1 + b2.v2);
            const float64 ra3 = row_sum(a3.v1 + a3.v2), rb3 = row_sum(b3.v1 + b3.v2);
            const int p = o >> 1;  // 0..47

            // q = 0: chunk 0, lane p (0..47)
            ev0 = v_f32_sel_eq_i32_b(ilanes, p, ra0, ev0);
            od0 = v_f32_sel_eq_i32_b(ilanes, p, rb0, od0);
            // q = 1: p < 16 -> chunk 0 lane 48+p; p >= 16 -> chunk 1 lane p-16
            if (p < 16) {
                ev0 = v_f32_sel_eq_i32_b(ilanes, 48 + p, ra1, ev0);
                od0 = v_f32_sel_eq_i32_b(ilanes, 48 + p, rb1, od0);
            } else {
                ev1 = v_f32_sel_eq_i32_b(ilanes, p - 16, ra1, ev1);
                od1 = v_f32_sel_eq_i32_b(ilanes, p - 16, rb1, od1);
            }
            // q = 2: p < 32 -> chunk 1 lane 32+p; p >= 32 -> chunk 2 lane p-32
            if (p < 32) {
                ev1 = v_f32_sel_eq_i32_b(ilanes, 32 + p, ra2, ev1);
                od1 = v_f32_sel_eq_i32_b(ilanes, 32 + p, rb2, od1);
            } else {
                ev2 = v_f32_sel_eq_i32_b(ilanes, p - 32, ra2, ev2);
                od2 = v_f32_sel_eq_i32_b(ilanes, p - 32, rb2, od2);
            }
            // q = 3: chunk 2, lane 16+p (16..63)
            ev2 = v_f32_sel_eq_i32_b(ilanes, 16 + p, ra3, ev2);
            od2 = v_f32_sel_eq_i32_b(ilanes, 16 + p, rb3, od2);
        }

        const int base = blk * 384;
        float64_pair_t p0 = {ev0, od0}, p1 = {ev1, od1}, p2 = {ev2, od2};
        int5 oc = {base, 0, 0, 0, 0};
        v_bf16_st_tnsr(oc, ba, v_convert_f32_to_bf16_all_b(p0));
        oc[0] = base + 128; v_bf16_st_tnsr(oc, ba, v_convert_f32_to_bf16_all_b(p1));
        oc[0] = base + 256; v_bf16_st_tnsr(oc, ba, v_convert_f32_to_bf16_all_b(p2));
    }
}
