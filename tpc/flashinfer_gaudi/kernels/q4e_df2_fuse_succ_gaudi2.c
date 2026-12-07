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
__local__ float fs_pv[3][16];
__local__ int   fs_pi[3][16];

void main(tensor part_val, tensor part_idx, tensor h_proj, tensor succ_cb,
          tensor cands_out, tensor unary_out, tensor fused_succ, int depth_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vocab = get_dim_size(succ_cb, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    #pragma loop_unroll(1)
    for (int s = start[0]; s < end[0]; ++s) {
        const int d = depth_off + s;

        // 1. Load 3 x 16 partition top-16 into SLM; use O(16) 3-way sorted merge when partitions are pre-sorted!
        int sorted = 1;
        #pragma loop_unroll(1)
        for (int p = 0; p < 3; ++p) {
            int5 pc = {0, p, s, 0, 0};
            __global__ float* vp = (__global__ float*)gen_addr(pc, part_val);
            __global__ int*   ip = (__global__ int*)gen_addr(pc, part_idx);
            float prev_v = 3.402823466e+38f;
            int prev_i = -1;
            #pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                const float v = s_f32_ld_g_inc(&vp);
                const int   id = s_i32_ld_g_inc(&ip);
                fs_pv[p][k] = v;
                fs_pi[p][k] = id;
                if (v > prev_v || (v == prev_v && id < prev_i)) sorted = 0;
                prev_v = v; prev_i = id;
            }
        }
        int64 vc = 0;
        float64 vu = -1.0e30f;
        if (sorted) {
            int i0 = 0, i1 = 0, i2 = 0;
            #pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                float bv = -3.402823466e+38f;
                int bid = 0x7fffffff, bp = 0;
                if (i0 < 16) { bv = fs_pv[0][i0]; bid = fs_pi[0][i0]; bp = 0; }
                if (i1 < 16) {
                    const float v1 = fs_pv[1][i1]; const int id1 = fs_pi[1][i1];
                    if (v1 > bv || (v1 == bv && id1 < bid)) { bv = v1; bid = id1; bp = 1; }
                }
                if (i2 < 16) {
                    const float v2 = fs_pv[2][i2]; const int id2 = fs_pi[2][i2];
                    if (v2 > bv || (v2 == bv && id2 < bid)) { bv = v2; bid = id2; bp = 2; }
                }
                fs_v[k] = bv; fs_i[k] = bid;
                if (bp == 0) ++i0; else if (bp == 1) ++i1; else ++i2;
                vc = v_i32_sel_eq_i32_b(ilanes, k, bid, vc);
                vu = v_f32_sel_eq_i32_b(ilanes, k, bv, vu);
            }
        } else {
            #pragma loop_unroll(1)
            for (int p = 0; p < 3; ++p)
                #pragma loop_unroll(1)
                for (int k = 0; k < 16; ++k) { fs_v[p * 16 + k] = fs_pv[p][k]; fs_i[p * 16 + k] = fs_pi[p][k]; }
            #pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                int bi = k; float bv = fs_v[k]; int bid = fs_i[k];
                #pragma loop_unroll(1)
                for (int j = k + 1; j < 48; ++j) {
                    const float vj = fs_v[j]; const int ij = fs_i[j];
                    if (vj > bv || (vj == bv && ij < bid)) { bv = vj; bid = ij; bi = j; }
                }
                if (bi != k) { fs_v[bi] = fs_v[k]; fs_i[bi] = fs_i[k]; fs_v[k] = bv; fs_i[k] = bid; }
                vc = v_i32_sel_eq_i32_b(ilanes, k, bid, vc);
                vu = v_f32_sel_eq_i32_b(ilanes, k, bv, vu);
            }
        }

        // Single 256B-aligned vector store per depth -> ZERO cross-TPC SRAM RMW races!
        int5 dc = {0, d, 0, 0, 0};
        v_i32_st_tnsr(dc, cands_out, vc);
        v_f32_st_tnsr(dc, unary_out, vu);

        // 2. Pre-fuse fused_succ[0..255, k, d] with 2-deep SWP HBM prefetch across k=0..15!
        int5 hc0 = {0, s, 0, 0, 0}, hc1 = {128, s, 0, 0, 0};
        const float64_pair_t hp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_proj, SW_L0CS));
        const float64_pair_t hp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_proj, SW_L0CS));

        int cid0 = fs_i[0];
        if (cid0 < 0 || cid0 >= vocab) cid0 = 0;
        int5 sc0 = {0, cid0, 0, 0, 0}, sc1 = {128, cid0, 0, 0, 0};
        bfloat128 b0 = v_bf16_ld_tnsr_b(sc0, succ_cb, SW_L0CS);
        bfloat128 b1 = v_bf16_ld_tnsr_b(sc1, succ_cb, SW_L0CS);

        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            bfloat128 nb0 = b0, nb1 = b1;
            if (k + 1 < 16) {
                int ncid = fs_i[k + 1];
                if (ncid < 0 || ncid >= vocab) ncid = 0;
                sc0[1] = ncid; sc1[1] = ncid;
                nb0 = v_bf16_ld_tnsr_b(sc0, succ_cb, SW_L0CS);
                nb1 = v_bf16_ld_tnsr_b(sc1, succ_cb, SW_L0CS);
            }
            const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(b1);
            float64_pair_t f0 = {s0.v1 * hp0.v1, s0.v2 * hp0.v2};
            float64_pair_t f1 = {s1.v1 * hp1.v1, s1.v2 * hp1.v2};
            int5 oc0 = {0, k, d, 0, 0}, oc1 = {128, k, d, 0, 0};
            v_bf16_st_tnsr(oc0, fused_succ, v_convert_f32_to_bf16_all_b(f0));
            v_bf16_st_tnsr(oc1, fused_succ, v_convert_f32_to_bf16_all_b(f1));
            b0 = nb0; b1 = nb1;
        }
    }
}
