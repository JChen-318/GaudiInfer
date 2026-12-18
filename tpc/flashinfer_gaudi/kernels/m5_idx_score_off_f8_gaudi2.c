// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Tiled FP8 DSA Lightning Indexer Causal Token Scorer (0..1M context!):
//   Since iq_sc[h, t] > 0 and ik_sc[s] > 0, ReLU(raw * iq_sc * ik_sc) = ReLU(raw) * iq_sc * ik_sc!
//   out[s_off + j, t] = (s_off + j <= pos0 + t)
//       ? ik_sc[s_off + j] * sum_{h=0..3} (iw[h, t] * weights_scale * iq_sc[h, t]) * relu(scores_4h[j, h, t])
//       : -1e30f
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S_c, 4, T]
//   ikw        bf16 [132, T]
//   iq_sc      f32  [4, T]
//   ik_sc      f32  [cap]
//   pos0       i32  [1]
//   out        f32  [S_tot, T]
// Scalar params: SRF 0 = weights_scale (float), SRF 1 = s_off (int, multiple of 64).
// Index space: [S_c / 64, T].

void main(tensor scores_4h, tensor ikw, tensor iq_sc, tensor ik_sc, tensor pos0, tensor out,
          float weights_scale, int s_off)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);

    for (int t = start[1]; t < end[1]; ++t) {
        const int lim = p0 + t + 1;
        int5 wc = {128, t, 0, 0, 0};
        int5 qc = {0,   t, 0, 0, 0};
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

        for (int sg = start[0]; sg < end[0]; ++sg) {
            const int j0 = sg << 6;
            const int gj0 = s_off + j0;
            int5 oc = {gj0, t, 0, 0, 0};
            if (gj0 >= lim) {
                v_f32_st_tnsr(oc, out, neg_inf);
                continue;
            }
            const int64 jidx = lanes + gj0;
            int5 sc = {j0, 0, t, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f) * w0;
            sc[1] = 1; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w1, acc);
            sc[1] = 2; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w2, acc);
            sc[1] = 3; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f), w3, acc);

            int5 kc = {gj0, 0, 0, 0, 0};
            acc = acc * v_f32_ld_tnsr_b(kc, ik_sc, SW_L0CS);
            const float64 masked = v_f32_sel_less_i32_b(jidx, lim, acc, -1.0e30f);
            v_f32_st_tnsr(oc, out, masked);
        }
    }
}
