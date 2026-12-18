// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill Rolling-SRAM FP8 Causal Tile-Max DSA Lightning Indexer Scorer (0..1M context!).
// Folds positive per-head query scale iq_sc[h, t] into w_h and applies positive per-key scale ik_sc[s]
// ONCE per 16/32-token tile (max_{t}(acc_t * ksc) == (max_{t} acc_t) * ksc for ksc > 0)!
//
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S_sub, 4, T_sub]   (SRAM)
//   ikw        bf16 [132, T]            (HBM)
//   iq_sc      f32  [4, T]              (HBM)
//   ik_sc      f32  [cap]               (HBM)
//   pos0       i32  [1]
//   tile_isc   f32  [S_tot, N_TILES_BUF]
// Scalar params:
//   SRF 0: weights_scale (float)
//   SRF 1: s_off         (int, multiple of 64)
//   SRF 2: t_off         (int)
//   SRF 3: tile_out_base (int)
//   SRF 4: qt            (int: 16 or 32)
// Index space: [(S_sub / 64) * (T_sub / qt)].

void main(tensor scores_4h, tensor ikw, tensor iq_sc, tensor ik_sc, tensor pos0, tensor tile_isc,
          float weights_scale, int s_off, int t_off, int tile_out_base, int qt)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_sub  = get_dim_size(scores_4h, 0);
    const int n_sg   = S_sub >> 6;
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int ti_sub = wi / n_sg;
        const int sg     = wi - ti_sub * n_sg;
        const int j0     = sg << 6;
        const int gj0    = s_off + j0;
        const int t0_sub = ti_sub * qt;
        const int t0_gl  = t_off + t0_sub;
        const int ti_out = tile_out_base + ti_sub;

        int5 oc = {gj0, ti_out, 0, 0, 0};
        const int tile_lim = p0 + t0_gl + qt;
        if (gj0 >= tile_lim) {
            v_f32_st_tnsr(oc, tile_isc, neg_inf);
            continue;
        }

        const int64 jidx = lanes + gj0;
        int5 kc = {gj0, 0, 0, 0, 0};
        const float64 ksc = v_f32_ld_tnsr_b(kc, ik_sc, SW_L0CS);
        float64 vmax = neg_inf;

        #pragma loop_unroll(1)
        for (int lt = 0; lt < qt; ++lt) {
            const int lim = p0 + t0_gl + lt + 1;
            if (gj0 >= lim) continue;
            const int t_gl  = t0_gl + lt;
            const int t_sub = t0_sub + lt;
            int5 wc = {128, t_gl, 0, 0, 0};
            int5 qc = {0,   t_gl, 0, 0, 0};
            const float64 w0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc)));
            wc[0] = 129; qc[0] = 1;
            const float64 w1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc)));
            wc[0] = 130; qc[0] = 2;
            const float64 w2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc)));
            wc[0] = 131; qc[0] = 3;
            const float64 w3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc)));

            int5 sc = {j0, 0, t_sub, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f) * w0;
            sc[1] = 1; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w1, acc);
            sc[1] = 2; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w2, acc);
            sc[1] = 3; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w3, acc);

            if (gj0 + 64 > lim) {
                acc = v_f32_sel_less_i32_b(jidx, lim, acc, neg_inf);
            }
            vmax = v_f32_max_b(vmax, acc);
        }
        if (gj0 + 64 > tile_lim) {
            vmax = v_f32_sel_less_i32_b(jidx, tile_lim, vmax * ksc, neg_inf);
        } else {
            vmax = vmax * ksc;
        }
        v_f32_st_tnsr(oc, tile_isc, vmax);
    }
}
