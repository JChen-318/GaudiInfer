// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA Indexer block scorer (LUT-free, Direct & Synapse safe):
//   block_scores[b, t] = (b < (pos0 + t + 1) / 4) ? (sum_{h=0..3} ReLU(scores_4h[b, h, t])) * (1 / sqrt(128)) : -1e30f
// Tensors (dim 0 fastest):
//   scores_4h  f32 [NB, 4, T]   (output of idx_q [T, 4, 128] @ idx_blk_k [NB, 128]^T in F32; NB % 64 == 0)
//   pos0       i32 [1]          (starting sequence position of query row 0)
//   out        f32 [NB, T]
// Index space: [NB / 64, T]. Params: none.

void main(tensor scores_4h, tensor pos0, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    for (int t = start[1]; t < end[1]; ++t) {
        const int valid_nb = (p0 + t + 1) >> 2;
        for (int bg = start[0]; bg < end[0]; ++bg) {
            const int b0 = bg << 6;
            const int64 bidx = lanes + b0;
            int5 sc = {b0, 0, t, 0, 0};
            float64 acc = v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f);
            sc[1] = 1; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f);
            sc[1] = 2; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f);
            sc[1] = 3; acc = acc + v_f32_max_b(v_f32_ld_tnsr_b(sc, scores_4h), 0.0f);
            acc = acc * scale;
            const float64 masked = v_f32_sel_less_i32_b(bidx, valid_nb, acc, -1.0e30f);
            int5 oc = {b0, t, 0, 0, 0};
            v_f32_st_tnsr(oc, out, masked);
        }
    }
}
