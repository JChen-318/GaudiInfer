// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill Rolling-SRAM [128,128]-Block FP8 -> Exact BF16 Expert Dequantizer!
// Uses native v_convert_f8_to_bf16_all_b (even bytes -> v1, odd bytes -> v2) to un-interleave FOR FREE:
//   mode == 0 (w2):  out[g*256, k, bi] = v1 * s0, out[g*256+128, k, bi] = v2 * s1  (contiguous [0..2047]!)
//   mode == 1 (w13): out[g*128, k, bi] = v1 * sg, out[F + g*128, k, bi] = v2 * su  (contiguous [gate(512) | up(512)]!)
// Tensors (dim 0 fastest):
//   w_q    f8   [cols, K, E]
//   w_s    f32  [cols/128, K/128, E]
//   e_list i32  [B_e]
//   out    bf16 [cols, K, B_e]   (in on-chip 48 MiB SRAM!)
// Index space: [24] (flat 24-TPC balanced loop!). Params: mode (i32: 0 = w2, 1 = w13).

void main(tensor w_q, tensor w_s, tensor e_list, tensor out, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int COLS   = get_dim_size(w_q, 0);
    const int NG     = COLS >> 8;            // 4 (w13) or 8 (w2)
    const int HALF   = COLS >> 1;            // 512 (w13)
    const int K      = get_dim_size(w_q, 1); // 2048 (w13) or 512 (w2)
    const int KB     = K >> 7;               // 16 or 4
    const int B_e    = get_dim_size(e_list, 0);

    const int total_kb = NG * B_e * KB;
    const int per      = (total_kb + 23) / 24;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > total_kb) t1 = total_kb;
        int cur = t0;
        #pragma loop_unroll(1)
        for (; cur < t1; ) {
            const int g_idx = cur / KB;
            const int kb0   = cur - g_idx * KB;
            int kb1 = KB;
            if (cur + (KB - kb0) > t1) kb1 = kb0 + (t1 - cur);
            cur += (kb1 - kb0);

            const int bi = g_idx / NG;
            const int g  = g_idx - bi * NG;
            int5 ec = {bi, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, e_list));
            if (e < 0) continue;

            const int n0 = g << 8;
            const int o0_col = mode ? (g << 7) : n0;
            const int o1_col = mode ? (HALF + (g << 7)) : (n0 + 128);
            int5 wc = {n0, kb0 << 7, e, 0, 0};
            int5 o0 = {o0_col, 0, bi, 0, 0};
            int5 o1 = {o1_col, 0, bi, 0, 0};

            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb1; ++kb) {
                int5 sc0 = {g << 1, kb, e, 0, 0}, sc1 = {(g << 1) + 1, kb, e, 0, 0};
                const float sf0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w_s));
                const float sf1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w_s));
                const float64_pair_t sp0 = {(float64)sf0, (float64)sf0};
                const float64_pair_t sp1 = {(float64)sf1, (float64)sf1};
                const bfloat128 s0 = v_convert_f32_to_bf16_all_b(sp0);
                const bfloat128 s1 = v_convert_f32_to_bf16_all_b(sp1);

                const int k0 = kb << 7;
                wc[1] = k0 + 0; minifloat256 q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 1; minifloat256 q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 2; minifloat256 q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 3; minifloat256 q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);

                #pragma loop_unroll(1)
                for (int ks = 0; ks < 128; ks += 4) {
                    const int k = k0 + ks;
                    const int has_n = (ks + 4 < 128);
                    const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(q0);
                    const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(q1);
                    if (has_n) {
                        wc[1] = k + 4; q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 5; q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                    }
                    const bfloat128_pair_t p2 = v_convert_f8_to_bf16_all_b(q2);
                    const bfloat128_pair_t p3 = v_convert_f8_to_bf16_all_b(q3);
                    if (has_n) {
                        wc[1] = k + 6; q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 7; q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                    }
                    o0[1] = k + 0; o1[1] = k + 0; v_bf16_st_tnsr(o0, out, p0.v1 * s0); v_bf16_st_tnsr(o1, out, p0.v2 * s1);
                    o0[1] = k + 1; o1[1] = k + 1; v_bf16_st_tnsr(o0, out, p1.v1 * s0); v_bf16_st_tnsr(o1, out, p1.v2 * s1);
                    o0[1] = k + 2; o1[1] = k + 2; v_bf16_st_tnsr(o0, out, p2.v1 * s0); v_bf16_st_tnsr(o1, out, p2.v2 * s1);
                    o0[1] = k + 3; o1[1] = k + 3; v_bf16_st_tnsr(o0, out, p3.v1 * s0); v_bf16_st_tnsr(o1, out, p3.v2 * s1);
                }
            }
        }
    }
}
