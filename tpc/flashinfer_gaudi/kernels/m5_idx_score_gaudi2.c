// SPDX-License-Identifier: Apache-2.0
// Mistral 5 DSA Lightning Indexer causal token scorer (LUT-free, Direct & Synapse safe):
//   out[j, t] = (j <= pos0 + t) ? sum_{h=0..3} (iw[h, t] * weights_scale) * relu(scores_4h[j, h, t]) : -1e30f
// Reads iw directly from ikw[128..131, t] (zero slice copy!).
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S, 4, T]   (S % 64 == 0)
//   ikw        bf16 [132, T]
//   pos0       i32  [1]
//   out        f32  [S, T]
// Scalar param (SRF 0): weights_scale (float, 128^-0.5 * 4^-0.5 = 0.04419417382415922f).
// Index space: [S / 64, T].

void main(tensor scores_4h, tensor ikw, tensor pos0, tensor out, float weights_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int t = start[1]; t < end[1]; ++t) {
        const int lim = p0 + t + 1;
        int5 wc = {128, t, 0, 0, 0};
        const float64 w0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 129;
        const float64 w1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 130;
        const float64 w2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 131;
        const float64 w3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale);

        for (int sg = start[0]; sg < end[0]; ++sg) {
            const int j0 = sg << 6;
            const int64 jidx = lanes + j0;
            int5 sc = {j0, 0, t, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f) * w0;
            sc[1] = 1; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f), w1, acc);
            sc[1] = 2; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f), w2, acc);
            sc[1] = 3; acc = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f), w3, acc);

            const float64 masked = v_f32_sel_less_i32_b(jidx, lim, acc, -1.0e30f);
            int5 oc = {j0, t, 0, 0, 0};
            v_f32_st_tnsr(oc, out, masked);
        }
    }
}
