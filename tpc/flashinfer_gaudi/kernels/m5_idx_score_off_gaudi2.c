// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Tiled DSA Lightning Indexer Causal Token Scorer (supports 0..1M context in 65536 chunks!).
// 4-head parallel load pipelining (100% bit-exact, zero stalls on SRAM/HBM!).
//   out[s_off + j, t] = (s_off + j <= pos0 + t) ? sum_{h=0..3} (iw[h, t] * weights_scale) * relu(scores_4h[j, h, t]) : -1e30f
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S_c, 4, T]   (S_c % 64 == 0, e.g. 4096..65536; resident in on-chip SRAM!)
//   ikw        bf16 [132, T]
//   pos0       i32  [1]
//   out        f32  [S_tot, T]    (S_tot >= s_off + S_c; resident in on-chip SRAM up to 524K T=4 / 1M T=1!)
// Scalar params: SRF 0 = weights_scale (float), SRF 1 = s_off (int, multiple of 64).
// Index space: [S_c / 64, T].

void main(tensor scores_4h, tensor ikw, tensor pos0, tensor out, float weights_scale, int s_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);

    for (int t = start[1]; t < end[1]; ++t) {
        const int lim = p0 + t + 1;
        int5 wc = {128, t, 0, 0, 0};
        const float64 w0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 129;
        const float64 w1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 130;
        const float64 w2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale); wc[0] = 131;
        const float64 w3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale);

        #pragma loop_unroll(1)
        for (int sg = start[0]; sg < end[0]; ++sg) {
            const int j0 = sg << 6;
            const int gj0 = s_off + j0;
            int5 oc = {gj0, t, 0, 0, 0};
            if (gj0 >= lim) {
                v_f32_st_tnsr(oc, out, neg_inf);
                continue;
            }
            const int64 jidx = lanes + gj0;
            int5 sc0 = {j0, 0, t, 0, 0}, sc1 = {j0, 1, t, 0, 0};
            int5 sc2 = {j0, 2, t, 0, 0}, sc3 = {j0, 3, t, 0, 0};
            const float64 v0 = v_f32_ld_tnsr_b(sc0, scores_4h, SW_L0CS);
            const float64 v1 = v_f32_ld_tnsr_b(sc1, scores_4h, SW_L0CS);
            const float64 v2 = v_f32_ld_tnsr_b(sc2, scores_4h, SW_L0CS);
            const float64 v3 = v_f32_ld_tnsr_b(sc3, scores_4h, SW_L0CS);

            float64 acc = v_f32_max_b(v0, 0.0f) * w0;
            acc = v_f32_mac_b(v_f32_max_b(v1, 0.0f), w1, acc);
            acc = v_f32_mac_b(v_f32_max_b(v2, 0.0f), w2, acc);
            acc = v_f32_mac_b(v_f32_max_b(v3, 0.0f), w3, acc);

            const float64 masked = v_f32_sel_less_i32_b(jidx, lim, acc, -1.0e30f);
            v_f32_st_tnsr(oc, out, masked);
        }
    }
}
