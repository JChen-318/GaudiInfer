// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill Rolling-SRAM Causal Tile-Max DSA Lightning Indexer Scorer.
// SLM-cached weights tm_w[128] + 4-way token unroll (lt += 4) + head-pipelined SRAM loads:
// hides 4-cycle VPU MAC latency AND SRAM load latency with ZERO NOPs and ZERO VRF spills!
// 100% bit-exact left-to-right head sum order (h = 0, 1, 2, 3).
//
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S_sub, 4, T_sub]   (SRAM, S_sub % 64 == 0)
//   ikw        bf16 [132, T]            (HBM)
//   pos0       i32  [1]
//   tile_isc   f32  [S_tot, N_TILES_BUF]
// Scalar params: weights_scale, s_off, t_off, tile_out_base, qt.
// Index space: [(S_sub / 64) * (T_sub / qt)].

__local__ float tm_w[128];  // 32 tokens x 4 heads = 128 floats (512 B SLM)

void main(tensor scores_4h, tensor ikw, tensor pos0, tensor tile_isc,
          float weights_scale, int s_off, int t_off, int tile_out_base, int qt)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S_sub = get_dim_size(scores_4h, 0);
    const int n_sg  = S_sub >> 6;
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0), SW_L0CD);
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);

    int cached_ti = -1;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int ti_sub = wi / n_sg;
        const int sg_raw = wi - ti_sub * n_sg;
        const int sg     = (sg_raw + ((ti_sub * 17) & (n_sg - 1))) & (n_sg - 1);
        const int j0     = sg << 6;
        const int gj0    = s_off + j0;
        const int t0_sub = ti_sub * qt;
        const int t0_gl  = t_off + t0_sub;
        const int ti_out = tile_out_base + ti_sub;

        int5 oc = {gj0, ti_out, 0, 0, 0};
        if (gj0 >= p0 + t0_gl + qt) {
            v_f32_st_tnsr(oc, tile_isc, neg_inf);
            continue;
        }

        if (ti_sub != cached_ti) {
            #pragma loop_unroll(1)
            for (int lt = 0; lt < qt; ++lt) {
                const int t_gl = t0_gl + lt;
                int5 wc = {128, t_gl, 0, 0, 0};
                tm_w[(lt << 2) + 0] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale; wc[0] = 129;
                tm_w[(lt << 2) + 1] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale; wc[0] = 130;
                tm_w[(lt << 2) + 2] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale; wc[0] = 131;
                tm_w[(lt << 2) + 3] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale;
            }
            cached_ti = ti_sub;
        }

        const int64 jidx = lanes + gj0;
        float64 vmax = neg_inf;
        const int full_vis = (gj0 + 64 <= p0 + t0_gl + 1);

        if (full_vis) {
            // 4-way token unroll + head-pipelined SRAM loads + tile-staggered token order (zero bank conflicts!)
            float64 vmax0 = neg_inf, vmax1 = neg_inf, vmax2 = neg_inf, vmax3 = neg_inf;
            const int lt_rot = (qt == 32) ? ((ti_sub & 3) << 3) : 0;
            int li = 0;
            #pragma loop_unroll(1)
            for (; li + 4 <= qt; li += 4) {
                const int lt = (qt == 32) ? ((li + lt_rot) & 31) : li;
                const int t0 = t0_sub + lt;
                const int wb = lt << 2;

                int5 c0 = {j0, 0, t0 + 0, 0, 0}, c1 = {j0, 0, t0 + 1, 0, 0};
                int5 c2 = {j0, 0, t0 + 2, 0, 0}, c3 = {j0, 0, t0 + 3, 0, 0};
                // Prime head 0
                float64 r0 = v_f32_ld_tnsr_b(c0, scores_4h, SW_L0CS);
                float64 r1 = v_f32_ld_tnsr_b(c1, scores_4h, SW_L0CS);
                float64 r2 = v_f32_ld_tnsr_b(c2, scores_4h, SW_L0CS);
                float64 r3 = v_f32_ld_tnsr_b(c3, scores_4h, SW_L0CS);

                // Prefetch head 1 while computing head 0
                c0[1] = 1; c1[1] = 1; c2[1] = 1; c3[1] = 1;
                float64 n0 = v_f32_ld_tnsr_b(c0, scores_4h, SW_L0CS);
                float64 n1 = v_f32_ld_tnsr_b(c1, scores_4h, SW_L0CS);
                float64 n2 = v_f32_ld_tnsr_b(c2, scores_4h, SW_L0CS);
                float64 n3 = v_f32_ld_tnsr_b(c3, scores_4h, SW_L0CS);

                const float w00 = tm_w[wb + 0], w10 = tm_w[wb + 4], w20 = tm_w[wb + 8], w30 = tm_w[wb + 12];
                float64 acc0 = v_f32_max_b(r0, 0.0f) * w00;
                float64 acc1 = v_f32_max_b(r1, 0.0f) * w10;
                float64 acc2 = v_f32_max_b(r2, 0.0f) * w20;
                float64 acc3 = v_f32_max_b(r3, 0.0f) * w30;

                // Prefetch head 2 while computing head 1
                c0[1] = 2; c1[1] = 2; c2[1] = 2; c3[1] = 2;
                r0 = v_f32_ld_tnsr_b(c0, scores_4h, SW_L0CS);
                r1 = v_f32_ld_tnsr_b(c1, scores_4h, SW_L0CS);
                r2 = v_f32_ld_tnsr_b(c2, scores_4h, SW_L0CS);
                r3 = v_f32_ld_tnsr_b(c3, scores_4h, SW_L0CS);

                const float w01 = tm_w[wb + 1], w11 = tm_w[wb + 5], w21 = tm_w[wb + 9], w31 = tm_w[wb + 13];
                acc0 = v_f32_mac_b(v_f32_max_b(n0, 0.0f), w01, acc0);
                acc1 = v_f32_mac_b(v_f32_max_b(n1, 0.0f), w11, acc1);
                acc2 = v_f32_mac_b(v_f32_max_b(n2, 0.0f), w21, acc2);
                acc3 = v_f32_mac_b(v_f32_max_b(n3, 0.0f), w31, acc3);

                // Prefetch head 3 while computing head 2
                c0[1] = 3; c1[1] = 3; c2[1] = 3; c3[1] = 3;
                n0 = v_f32_ld_tnsr_b(c0, scores_4h, SW_L0CS);
                n1 = v_f32_ld_tnsr_b(c1, scores_4h, SW_L0CS);
                n2 = v_f32_ld_tnsr_b(c2, scores_4h, SW_L0CS);
                n3 = v_f32_ld_tnsr_b(c3, scores_4h, SW_L0CS);

                const float w02 = tm_w[wb + 2], w12 = tm_w[wb + 6], w22 = tm_w[wb + 10], w32 = tm_w[wb + 14];
                acc0 = v_f32_mac_b(v_f32_max_b(r0, 0.0f), w02, acc0);
                acc1 = v_f32_mac_b(v_f32_max_b(r1, 0.0f), w12, acc1);
                acc2 = v_f32_mac_b(v_f32_max_b(r2, 0.0f), w22, acc2);
                acc3 = v_f32_mac_b(v_f32_max_b(r3, 0.0f), w32, acc3);

                // Compute head 3 + reduce
                const float w03 = tm_w[wb + 3], w13 = tm_w[wb + 7], w23 = tm_w[wb + 11], w33 = tm_w[wb + 15];
                acc0 = v_f32_mac_b(v_f32_max_b(n0, 0.0f), w03, acc0);
                acc1 = v_f32_mac_b(v_f32_max_b(n1, 0.0f), w13, acc1);
                acc2 = v_f32_mac_b(v_f32_max_b(n2, 0.0f), w23, acc2);
                acc3 = v_f32_mac_b(v_f32_max_b(n3, 0.0f), w33, acc3);

                vmax0 = v_f32_max_b(vmax0, acc0);
                vmax1 = v_f32_max_b(vmax1, acc1);
                vmax2 = v_f32_max_b(vmax2, acc2);
                vmax3 = v_f32_max_b(vmax3, acc3);
            }
            vmax = v_f32_max_b(v_f32_max_b(vmax0, vmax1), v_f32_max_b(vmax2, vmax3));
            for (int lt = li; lt < qt; ++lt) {
                const int t_sub = t0_sub + lt;
                const int wb = lt << 2;
                int5 s0 = {j0, 0, t_sub, 0, 0}, s1 = {j0, 1, t_sub, 0, 0};
                int5 s2 = {j0, 2, t_sub, 0, 0}, s3 = {j0, 3, t_sub, 0, 0};
                const float64 r0 = v_f32_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                const float64 r1 = v_f32_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                const float64 r2 = v_f32_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                const float64 r3 = v_f32_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                float64 acc = v_f32_max_b(r0, 0.0f) * tm_w[wb + 0];
                acc = v_f32_mac_b(v_f32_max_b(r1, 0.0f), tm_w[wb + 1], acc);
                acc = v_f32_mac_b(v_f32_max_b(r2, 0.0f), tm_w[wb + 2], acc);
                acc = v_f32_mac_b(v_f32_max_b(r3, 0.0f), tm_w[wb + 3], acc);
                vmax = v_f32_max_b(vmax, acc);
            }
        } else {
            #pragma loop_unroll(1)
            for (int lt = 0; lt < qt; ++lt) {
                const int lim = p0 + t0_gl + lt + 1;
                if (gj0 >= lim) continue;
                const int t_sub = t0_sub + lt;
                const int wb = lt << 2;
                int5 s0 = {j0, 0, t_sub, 0, 0}, s1 = {j0, 1, t_sub, 0, 0};
                int5 s2 = {j0, 2, t_sub, 0, 0}, s3 = {j0, 3, t_sub, 0, 0};
                const float64 r0 = v_f32_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                const float64 r1 = v_f32_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                const float64 r2 = v_f32_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                const float64 r3 = v_f32_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                float64 acc = v_f32_max_b(r0, 0.0f) * tm_w[wb + 0];
                acc = v_f32_mac_b(v_f32_max_b(r1, 0.0f), tm_w[wb + 1], acc);
                acc = v_f32_mac_b(v_f32_max_b(r2, 0.0f), tm_w[wb + 2], acc);
                acc = v_f32_mac_b(v_f32_max_b(r3, 0.0f), tm_w[wb + 3], acc);
                if (gj0 + 64 > lim) acc = v_f32_sel_less_i32_b(jidx, lim, acc, neg_inf);
                vmax = v_f32_max_b(vmax, acc);
            }
        }
        v_f32_st_tnsr(oc, tile_isc, vmax);
    }
}
