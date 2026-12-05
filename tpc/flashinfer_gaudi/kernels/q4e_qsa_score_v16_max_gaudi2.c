// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Vectorized QSA Indexer Union-Max Scorer across T=16 Speculative Tree Nodes (~0.015 ms/L)!
// Computes bsc_max[b] = max_{t=0..T-1}(sum_{h=0..3} ReLU(scores_4h[b, h, t])) * (1/sqrt(128)) for b < (pos0 >> 2).
// Tensors (dim 0 fastest):
//   scores_4h  f32 [NB, 4, T]
//   pos0       i32 [1]
//   out_max    f32 [NB, 1]
// Index space: [NB / 64] (split across 24 TPCs). Params: none.

void main(tensor scores_4h, tensor pos0, tensor out_max)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(scores_4h, 2);

    int5 pc = {0, 0, 0, 0, 0};
    const int nb_pref = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) >> 2;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float scale = 0.08838834764831845f;

    #pragma loop_unroll(1)
    for (int bg = start[0]; bg < end[0]; ++bg) {
        const int b0 = bg << 6;
        const int64 bidx = lanes + b0;
        if (b0 >= nb_pref) {
            int5 oc = {b0, 0, 0, 0, 0};
            v_f32_st_tnsr(oc, out_max, (float64)(-1.0e30f));
            continue;
        }
        float64 vmax = -1.0e30f;
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 sc = {b0, 0, t, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 1; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 2; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 3; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            vmax = v_f32_max_b(vmax, acc * scale);
        }
        const float64 masked = v_f32_sel_less_i32_b(bidx, nb_pref, vmax, -1.0e30f);
        int5 oc = {b0, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, out_max, masked);
    }
}
