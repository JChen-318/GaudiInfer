// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill Native-FP8 Rolling-SRAM [128,128]-Block FP8 -> Per-Expert FP8_143 Rescaler!
// Peeled unconditional ks<124 inner loop (~20 bundles vs 35 bundles = 1.75x faster!) + zero-cost K-permutation
// for w2 (mode==0) matching q4m_pf_swiglu_f8's 4-op direct FP8 quant output (eliminates 44-op pack in swiglu_f8!).
// Tensors (dim 0 fastest):
//   w_q      f8   [cols, K, E]
//   w_s      f32  [cols/128, K/128, E]
//   inv_smax f32  [E]           (1.0f / max_{nb, kb} w_s[nb, kb, e])
//   e_list   i32  [B_e]
//   out      f8   [cols, K, B_e] (in 32 MiB on-chip SRAM!)
// Index space: [24]. Params: mode (i32: 1=w13 linear K, 0=w2 permuted K matching swiglu_f8!).

#define Q4DEQ_BODY_4(Q0, Q1, Q2, Q3, O0, O1, O2, O3) do {                                         \
        const bfloat128_pair_t p0_ = v_convert_f8_to_bf16_all_b((Q0));                             \
        const bfloat128_pair_t p1_ = v_convert_f8_to_bf16_all_b((Q1));                             \
        const bfloat128_pair_t p2_ = v_convert_f8_to_bf16_all_b((Q2));                             \
        const bfloat128_pair_t p3_ = v_convert_f8_to_bf16_all_b((Q3));                             \
        const bfloat128 a0_ = p0_.v1 * r0, a1_ = p1_.v1 * r0, a2_ = p2_.v1 * r0, a3_ = p3_.v1 * r0; \
        const bfloat128 b0_ = p0_.v2 * r1, b1_ = p1_.v2 * r1, b2_ = p2_.v2 * r1, b3_ = p3_.v2 * r1; \
        minifloat256 t0_ = v_convert_bf16_to_f8_b(a0_, 0, SW_CLIP_FP, (minifloat256)0);            \
        minifloat256 t1_ = v_convert_bf16_to_f8_b(a1_, 0, SW_CLIP_FP, (minifloat256)0);            \
        minifloat256 t2_ = v_convert_bf16_to_f8_b(a2_, 0, SW_CLIP_FP, (minifloat256)0);            \
        minifloat256 t3_ = v_convert_bf16_to_f8_b(a3_, 0, SW_CLIP_FP, (minifloat256)0);            \
        (O0) = v_convert_bf16_to_f8_b(b0_, 1, SW_CLIP_FP, t0_);                                    \
        (O1) = v_convert_bf16_to_f8_b(b1_, 1, SW_CLIP_FP, t1_);                                    \
        (O2) = v_convert_bf16_to_f8_b(b2_, 1, SW_CLIP_FP, t2_);                                    \
        (O3) = v_convert_bf16_to_f8_b(b3_, 1, SW_CLIP_FP, t3_);                                    \
    } while (0)

void main(tensor w_q, tensor w_s, tensor inv_smax, tensor e_list, tensor out, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int COLS   = get_dim_size(w_q, 0);
    const int NG     = COLS >> 8;            // 4 (w13) or 8 (w2)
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

            int5 ismc = {e, 0, 0, 0, 0};
            const float inv_sm = s_f32_ld_g((__global__ float*)gen_addr(ismc, inv_smax));

            const int n0 = g << 8;
            int5 wc = {n0, kb0 << 7, e, 0, 0};
            int5 oc = {n0, 0, bi, 0, 0};

            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb1; ++kb) {
                int5 sc0 = {g << 1, kb, e, 0, 0}, sc1 = {(g << 1) + 1, kb, e, 0, 0};
                const float r0f = s_f32_ld_g((__global__ float*)gen_addr(sc0, w_s)) * inv_sm;
                const float r1f = s_f32_ld_g((__global__ float*)gen_addr(sc1, w_s)) * inv_sm;
                const float64_pair_t rp0 = {(float64)r0f, (float64)r0f};
                const float64_pair_t rp1 = {(float64)r1f, (float64)r1f};
                const bfloat128 r0 = v_convert_f32_to_bf16_all_b(rp0);
                const bfloat128 r1 = v_convert_f32_to_bf16_all_b(rp1);

                const int k0 = kb << 7;
                wc[1] = k0 + 0; minifloat256 q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 1; minifloat256 q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 2; minifloat256 q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 3; minifloat256 q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 4; minifloat256 q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 5; minifloat256 q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 6; minifloat256 q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k0 + 7; minifloat256 q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);

                if (mode != 0) {
                    // w13: double-buffered 8-load (2 KiB/TPC in-flight!) peeled ks<120 loop -> 0 spills!
                    #pragma loop_unroll(1)
                    for (int ks = 0; ks < 120; ks += 8) {
                        const int k = k0 + ks;
                        minifloat256 o0, o1, o2, o3;
                        Q4DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                        wc[1] = k + 8;  q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 9;  q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 10; q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 11; q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        oc[1] = k + 0; v_f8_st_tnsr(oc, out, o0);
                        oc[1] = k + 1; v_f8_st_tnsr(oc, out, o1);
                        oc[1] = k + 2; v_f8_st_tnsr(oc, out, o2);
                        oc[1] = k + 3; v_f8_st_tnsr(oc, out, o3);

                        Q4DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                        wc[1] = k + 12; q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 13; q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 14; q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 15; q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        oc[1] = k + 4; v_f8_st_tnsr(oc, out, o0);
                        oc[1] = k + 5; v_f8_st_tnsr(oc, out, o1);
                        oc[1] = k + 6; v_f8_st_tnsr(oc, out, o2);
                        oc[1] = k + 7; v_f8_st_tnsr(oc, out, o3);
                    }
                    minifloat256 o0, o1, o2, o3;
                    Q4DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                    oc[1] = k0 + 120; v_f8_st_tnsr(oc, out, o0);
                    oc[1] = k0 + 121; v_f8_st_tnsr(oc, out, o1);
                    oc[1] = k0 + 122; v_f8_st_tnsr(oc, out, o2);
                    oc[1] = k0 + 123; v_f8_st_tnsr(oc, out, o3);
                    Q4DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                    oc[1] = k0 + 124; v_f8_st_tnsr(oc, out, o0);
                    oc[1] = k0 + 125; v_f8_st_tnsr(oc, out, o1);
                    oc[1] = k0 + 126; v_f8_st_tnsr(oc, out, o2);
                    oc[1] = k0 + 127; v_f8_st_tnsr(oc, out, o3);
                } else {
                    // w2: double-buffered 8-load exact permuted K output matching q4m_pf_swiglu_f8!
                    const int kb_base = ((kb & 2) << 7) | (kb & 1);
                    #pragma loop_unroll(1)
                    for (int ks = 0; ks < 120; ks += 8) {
                        const int k = k0 + ks;
                        const int ok = kb_base | ((ks & 63) << 2) | ((ks & 64) >> 5);
                        minifloat256 o0, o1, o2, o3;
                        Q4DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                        wc[1] = k + 8;  q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 9;  q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 10; q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 11; q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        oc[1] = ok + 0;  v_f8_st_tnsr(oc, out, o0);
                        oc[1] = ok + 4;  v_f8_st_tnsr(oc, out, o1);
                        oc[1] = ok + 8;  v_f8_st_tnsr(oc, out, o2);
                        oc[1] = ok + 12; v_f8_st_tnsr(oc, out, o3);

                        Q4DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                        wc[1] = k + 12; q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 13; q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 14; q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        wc[1] = k + 15; q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                        oc[1] = ok + 16; v_f8_st_tnsr(oc, out, o0);
                        oc[1] = ok + 20; v_f8_st_tnsr(oc, out, o1);
                        oc[1] = ok + 24; v_f8_st_tnsr(oc, out, o2);
                        oc[1] = ok + 28; v_f8_st_tnsr(oc, out, o3);
                    }
                    const int ok = kb_base | (56 << 2) | 2;
                    minifloat256 o0, o1, o2, o3;
                    Q4DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                    oc[1] = ok + 0;  v_f8_st_tnsr(oc, out, o0);
                    oc[1] = ok + 4;  v_f8_st_tnsr(oc, out, o1);
                    oc[1] = ok + 8;  v_f8_st_tnsr(oc, out, o2);
                    oc[1] = ok + 12; v_f8_st_tnsr(oc, out, o3);
                    Q4DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                    oc[1] = ok + 16; v_f8_st_tnsr(oc, out, o0);
                    oc[1] = ok + 20; v_f8_st_tnsr(oc, out, o1);
                    oc[1] = ok + 24; v_f8_st_tnsr(oc, out, o2);
                    oc[1] = ok + 28; v_f8_st_tnsr(oc, out, o3);
                }
            }
        }
    }
}
