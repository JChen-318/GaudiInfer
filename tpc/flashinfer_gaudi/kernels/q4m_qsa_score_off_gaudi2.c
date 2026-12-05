// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Direct 1M-Context Chunked QSA Indexer Block Scorer (supports both T=1 & Verify V=4/8/16 union-max!):
//   is_union == 0 (T=1 / MTP):  valid_nb = (pos0 + 1) >> 2; out[b_l, 0] = (b_l + blk_off < valid_nb) ? sum_h ReLU(sc[b_l, h, 0]) * scale : -1e30f
//   is_union != 0 (Verify V):   valid_nb = pos0 >> 2;       out[b_l, 0] = (b_l + blk_off < valid_nb) ? max_t sum_h ReLU(sc[b_l, h, t]) * scale : -1e30f
// Enables 512K (NB=131072) & 1M (NB=262144) Decode/Verify/MTP by tiling existing *_idx_65536 MME templates (0 new MME captures!).
// Tensors (dim 0 fastest):
//   scores_4h  f32 [NB_sub, 4, T]   (NB_sub % 64 == 0, typically 65536)
//   pos0       i32 [1]
//   out_max    f32 [NB_sub, 1]
// Index space: [NB_sub / 64] (split across 24 TPCs). Params: blk_off (i32), is_union (i32).

void main(tensor scores_4h, tensor pos0, tensor out_max, int blk_off, int is_union)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(scores_4h, 2);

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int valid_nb = is_union ? (p0 >> 2) : ((p0 + 1) >> 2);
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float scale = 0.08838834764831845f;

    #pragma loop_unroll(1)
    for (int bg = start[0]; bg < end[0]; ++bg) {
        const int b0_l = bg << 6;
        const int b0   = b0_l + blk_off;
        if (b0 >= valid_nb) {
            int5 oc = {b0_l, 0, 0, 0, 0};
            v_f32_st_tnsr(oc, out_max, (float64)(-1.0e30f));
            continue;
        }
        const int64 bidx = lanes + b0;
        float64 vmax = -1.0e30f;
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 sc = {b0_l, 0, t, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 1; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 2; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            sc[1] = 3; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h, SW_L0CS), 0.0f);
            vmax = v_f32_max_b(vmax, acc * scale);
        }
        const float64 masked = v_f32_sel_less_i32_b(bidx, valid_nb, vmax, -1.0e30f);
        int5 oc = {b0_l, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, out_max, masked);
    }
}
