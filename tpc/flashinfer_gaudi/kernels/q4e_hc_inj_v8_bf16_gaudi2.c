// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct HC injection projection on TPC: inj_raw [4*T] = hn [10240, T] @ inj_w [10240, 4] (LUT-free).
// Processes 32-token blocks (128 bf16 = 256 bytes) so every TPC issues ONE 256-byte-aligned vector store -> ZERO RMW races!
// Tensors (dim 0 fastest):
//   hn      bf16 [10240, T]
//   inj_w   bf16 [10240, 4]
//   inj_raw bf16 [4 * T]       (flat contiguous [4, T])
// Index space: [(T + 31) / 32]. Params: none.
#include "norm_math_gaudi2.h"

void main(tensor hn, tensor inj_w, tensor inj_raw)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NV = get_dim_size(hn, 0) >> 7;  // 80
    const int T  = get_dim_size(hn, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int t0 = blk << 5;
        int nt = T - t0;
        if (nt > 32) nt = 32;
        if (nt <= 0) continue;

        float64 ev = 0.0f, od = 0.0f;
        int k = 0;
        for (; k + 1 < nt; k += 2) {
            const int t = t0 + k;
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            float128 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int col = v << 7;
                int5 xc0 = {col, t,     0, 0, 0};
                int5 xc1 = {col, t + 1, 0, 0, 0};
                const bfloat128 x0 = v_bf16_ld_tnsr_b(xc0, hn, SW_L0CS);
                const bfloat128 x1 = v_bf16_ld_tnsr_b(xc1, hn, SW_L0CS);
                int5 w0c = {col, 0, 0, 0, 0}, w1c = {col, 1, 0, 0, 0};
                int5 w2c = {col, 2, 0, 0, 0}, w3c = {col, 3, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(w0c, inj_w);
                const bfloat128 w1 = v_bf16_ld_tnsr_b(w1c, inj_w);
                const bfloat128 w2 = v_bf16_ld_tnsr_b(w2c, inj_w);
                const bfloat128 w3 = v_bf16_ld_tnsr_b(w3c, inj_w);
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, 0); b0 = v_bf16_mac_acc32_b(x1, w0, b0, 0);
                a1 = v_bf16_mac_acc32_b(x0, w1, a1, 0); b1 = v_bf16_mac_acc32_b(x1, w1, b1, 0);
                a2 = v_bf16_mac_acc32_b(x0, w2, a2, 0); b2 = v_bf16_mac_acc32_b(x1, w2, b2, 0);
                a3 = v_bf16_mac_acc32_b(x0, w3, a3, 0); b3 = v_bf16_mac_acc32_b(x1, w3, b3, 0);
            }
            const int l0 = k << 1;
            ev = v_f32_sel_eq_i32_b(ilanes, l0,     row_sum(a0.v1 + a0.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0,     row_sum(a1.v1 + a1.v2), od);
            ev = v_f32_sel_eq_i32_b(ilanes, l0 + 1, row_sum(a2.v1 + a2.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0 + 1, row_sum(a3.v1 + a3.v2), od);
            ev = v_f32_sel_eq_i32_b(ilanes, l0 + 2, row_sum(b0.v1 + b0.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0 + 2, row_sum(b1.v1 + b1.v2), od);
            ev = v_f32_sel_eq_i32_b(ilanes, l0 + 3, row_sum(b2.v1 + b2.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0 + 3, row_sum(b3.v1 + b3.v2), od);
        }
        if (k < nt) {
            const int t = t0 + k;
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int col = v << 7;
                int5 xc = {col, t, 0, 0, 0};
                const bfloat128 x = v_bf16_ld_tnsr_b(xc, hn, SW_L0CS);
                int5 w0c = {col, 0, 0, 0, 0}, w1c = {col, 1, 0, 0, 0};
                int5 w2c = {col, 2, 0, 0, 0}, w3c = {col, 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(w0c, inj_w), a0, 0);
                a1 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(w1c, inj_w), a1, 0);
                a2 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(w2c, inj_w), a2, 0);
                a3 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(w3c, inj_w), a3, 0);
            }
            const int l0 = k << 1;
            ev = v_f32_sel_eq_i32_b(ilanes, l0,     row_sum(a0.v1 + a0.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0,     row_sum(a1.v1 + a1.v2), od);
            ev = v_f32_sel_eq_i32_b(ilanes, l0 + 1, row_sum(a2.v1 + a2.v2), ev);
            od = v_f32_sel_eq_i32_b(ilanes, l0 + 1, row_sum(a3.v1 + a3.v2), od);
        }

        float64_pair_t p;
        p.v1 = ev; p.v2 = od;
        const bfloat128 out_v = v_convert_f32_to_bf16_all_b(p);
        int5 oc = {blk << 7, 0, 0, 0, 0};
        if (nt == 32) {
            v_bf16_st_tnsr(oc, inj_raw, out_v);
        } else {
            v_bf16_st_tnsr_partial(oc, inj_raw, out_v, (nt << 2) - 1, 0);
        }
    }
}
