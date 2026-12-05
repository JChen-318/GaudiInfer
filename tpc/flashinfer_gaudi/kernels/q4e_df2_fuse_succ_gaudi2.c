// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 0Tr-FGCB-Tree Step 1: Parallel top-16 partition merge + fused_succ precomputation (LUT-free).
// Runs across S TPCs in parallel (S=7 for 1-pass B=8, S=8 for Pass-2 B=16 -> < 5 us!).
// Computes path-independent (cands, unary, fused_succ = bf16(succ_cb[cands] * h_proj)) into SRAM scratch:
//   cands_out  i32  [64, S_TOT]      (256B aligned per depth d; lanes 0..15 valid -> ZERO SRAM RMW races!)
//   unary_out  f32  [64, S_TOT]      (256B aligned per depth d; lanes 0..15 valid -> ZERO SRAM RMW races!)
//   fused_succ bf16 [256, 16, S_TOT] (256B aligned per (k, d) -> 56 KiB for S_TOT=7, 120 KiB for S_TOT=15!)
// Tensors (dim 0 fastest):
//   part_val   f32  [64, 3, S]
//   part_idx   i32  [64, 3, S]
//   h_proj     bf16 [256, S]
//   succ_cb    bf16 [256, vocab]
//   cands_out  i32  [64, S_TOT]
//   unary_out  f32  [64, S_TOT]
//   fused_succ bf16 [256, 16, S_TOT]
// Index space: [S]. Params: depth_off (i32: 0 for Pass 1, 7 for Pass 2).

__local__ float fs_v[48];
__local__ int   fs_i[48];

void main(tensor part_val, tensor part_idx, tensor h_proj, tensor succ_cb,
          tensor cands_out, tensor unary_out, tensor fused_succ, int depth_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vocab = get_dim_size(succ_cb, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int s = start[0]; s < end[0]; ++s) {
        const int d = depth_off + s;

        // 1. Load 3 x 16 partition top-16 into SLM and select global top-16 descending
        for (int p = 0; p < 3; ++p) {
            for (int k = 0; k < 16; ++k) {
                int5 pc = {k, p, s, 0, 0};
                fs_v[p * 16 + k] = s_f32_ld_g((__global__ float*)gen_addr(pc, part_val));
                fs_i[p * 16 + k] = s_i32_ld_g((__global__ int*)gen_addr(pc, part_idx));
            }
        }
        int64 vc = 0;
        float64 vu = -1.0e30f;
        for (int k = 0; k < 16; ++k) {
            int bi = k;
            float bv = fs_v[k];
            int bid = fs_i[k];
            for (int j = k + 1; j < 48; ++j) {
                const float vj = fs_v[j];
                const int ij = fs_i[j];
                if (vj > bv || (vj == bv && ij < bid)) {
                    bv = vj;
                    bid = ij;
                    bi = j;
                }
            }
            if (bi != k) {
                fs_v[bi] = fs_v[k]; fs_i[bi] = fs_i[k];
                fs_v[k] = bv;       fs_i[k] = bid;
            }
            vc = v_i32_sel_eq_i32_b(ilanes, k, bid, vc);
            vu = v_f32_sel_eq_i32_b(ilanes, k, bv, vu);
        }

        // Single 256B-aligned vector store per depth -> ZERO cross-TPC SRAM RMW races!
        int5 dc = {0, d, 0, 0, 0};
        v_i32_st_tnsr(dc, cands_out, vc);
        v_f32_st_tnsr(dc, unary_out, vu);

        // 2. Pre-fuse fused_succ[0..255, k, d] = bf16(succ_cb[0..255, cid] * h_proj[0..255, s])
        int5 hc0 = {0, s, 0, 0, 0}, hc1 = {128, s, 0, 0, 0};
        const float64_pair_t hp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_proj, SW_L0CS));
        const float64_pair_t hp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_proj, SW_L0CS));

        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            int cid = fs_i[k];
            if (cid < 0 || cid >= vocab) cid = 0;
            int5 sc0 = {0, cid, 0, 0, 0}, sc1 = {128, cid, 0, 0, 0};
            const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, succ_cb, SW_L0CS));
            const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc1, succ_cb, SW_L0CS));
            float64_pair_t f0 = {s0.v1 * hp0.v1, s0.v2 * hp0.v2};
            float64_pair_t f1 = {s1.v1 * hp1.v1, s1.v2 * hp1.v2};
            int5 oc0 = {0, k, d, 0, 0}, oc1 = {128, k, d, 0, 0};
            v_bf16_st_tnsr(oc0, fused_succ, v_convert_f32_to_bf16_all_b(f0));
            v_bf16_st_tnsr(oc1, fused_succ, v_convert_f32_to_bf16_all_b(f1));
        }
    }
}
