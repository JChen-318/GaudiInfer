// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Verify16 Hybrid Heavy-MME FP8 Activation Gather (0 spills, ~12 us!).
// Tensors (dim 0 fastest):
//   x_f8   f8  [2560, T]
//   x_sc   f32 [64, T]
//   h_exp  i32 [16]
//   h_cnt  i32 [16]
//   h_tok  i32 [16, 16]
//   hm_a   f8  [2560, 16, 16]
//   hm_xsc f32 [64, 16, 16]
// Index space: [24] (24 TPCs load-balanced across all (h, m) rows with zero division!). Params: none.

void main(tensor x_f8, tensor x_sc, tensor h_exp, tensor h_cnt, tensor h_tok, tensor hm_a, tensor hm_xsc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NV     = get_dim_size(x_f8, 0) >> 8;  // 2560 / 256 = 10 vectors
    const int HMAX   = get_dim_size(h_exp, 0);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        int rem = tid;
        #pragma loop_unroll(1)
        for (int h = 0; h < HMAX; ++h) {
            int5 hc = {h, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(hc, h_exp));
            if (e < 0) break;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(hc, h_cnt));
            if (rem >= cnt) {
                rem -= cnt;
                continue;
            }
            #pragma loop_unroll(1)
            for (; rem < cnt; rem += 24) {
                const int m = rem;
                int5 tc = {m, h, 0, 0, 0};
                const int t = s_i32_ld_g((__global__ int*)gen_addr(tc, h_tok));
                int5 sc_in = {0, t, 0, 0, 0};
                const float64 xsc = v_f32_ld_tnsr_b(sc_in, x_sc);
                int5 sc_out = {0, m, h, 0, 0};
                v_f32_st_tnsr(sc_out, hm_xsc, xsc);
                #pragma loop_unroll(2)
                for (int v = 0; v < NV; ++v) {
                    int5 ic = {v << 8, t, 0, 0, 0};
                    int5 oc = {v << 8, m, h, 0, 0};
                    v_f8_st_tnsr(oc, hm_a, v_f8_ld_tnsr_b(ic, x_f8));
                }
            }
            rem -= cnt;
        }
    }
}
