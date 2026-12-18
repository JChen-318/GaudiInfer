// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 0Tr-FGCB-Tree Step 1 (Pruned Draft Vocab variant):
// Parallel top-16 partition merge + pruned->full vocab remap via dv_ids[N] + fused_succ precomputation!
// Tensors (dim 0 fastest):
//   0: part_val   f32  [64, 3, S]
//   1: part_idx   i32  [64, 3, S]      (pruned indices in [0..N))
//   2: h_proj     bf16 [256, S]
//   3: succ_cb    bf16 [256, vocab]    (full vocab selector codebook!)
//   4: cands_out  i32  [64, S_TOT]     (full-vocab token IDs!)
//   5: unary_out  f32  [64, S_TOT]
//   6: fused_succ bf16 [256, 16, S_TOT]
//   7: dv_ids     i32  [N]             (strictly sorted ascending full-vocab token IDs)
// Index space: [S]. Params: depth_off (i32: 0 for Pass 1, 7 for Pass 2).

__local__ float fsdv_v[48];
__local__ int   fsdv_i[48];
__local__ float fsdv_pv[3][16];
__local__ int   fsdv_pi[3][16];

void main(tensor part_val, tensor part_idx, tensor h_proj, tensor succ_cb,
          tensor cands_out, tensor unary_out, tensor fused_succ, tensor dv_ids, int depth_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int vocab = get_dim_size(succ_cb, 1);
    const int dv_n  = get_dim_size(dv_ids, 0);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    #pragma loop_unroll(1)
    for (int s = start[0]; s < end[0]; ++s) {
        const int d = depth_off + s;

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
                fsdv_pv[p][k] = v;
                fsdv_pi[p][k] = id;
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
                if (i0 < 16) { bv = fsdv_pv[0][i0]; bid = fsdv_pi[0][i0]; bp = 0; }
                if (i1 < 16) {
                    const float v1 = fsdv_pv[1][i1]; const int id1 = fsdv_pi[1][i1];
                    if (v1 > bv || (v1 == bv && id1 < bid)) { bv = v1; bid = id1; bp = 1; }
                }
                if (i2 < 16) {
                    const float v2 = fsdv_pv[2][i2]; const int id2 = fsdv_pi[2][i2];
                    if (v2 > bv || (v2 == bv && id2 < bid)) { bv = v2; bid = id2; bp = 2; }
                }
                if (bp == 0) ++i0; else if (bp == 1) ++i1; else ++i2;
                int rid = 0;
                if (bid >= 0 && bid < dv_n) {
                    int5 dvc = {bid, 0, 0, 0, 0};
                    rid = s_i32_ld_g((__global__ int*)gen_addr(dvc, dv_ids));
                }
                fsdv_v[k] = bv; fsdv_i[k] = rid;
                vc = v_i32_sel_eq_i32_b(ilanes, k, rid, vc);
                vu = v_f32_sel_eq_i32_b(ilanes, k, bv, vu);
            }
        } else {
            #pragma loop_unroll(1)
            for (int p = 0; p < 3; ++p)
                #pragma loop_unroll(1)
                for (int k = 0; k < 16; ++k) { fsdv_v[p * 16 + k] = fsdv_pv[p][k]; fsdv_i[p * 16 + k] = fsdv_pi[p][k]; }
            #pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                int bi = k; float bv = fsdv_v[k]; int bid = fsdv_i[k];
                #pragma loop_unroll(1)
                for (int j = k + 1; j < 48; ++j) {
                    const float vj = fsdv_v[j]; const int ij = fsdv_i[j];
                    if (vj > bv || (vj == bv && ij < bid)) { bv = vj; bid = ij; bi = j; }
                }
                if (bi != k) { fsdv_v[bi] = fsdv_v[k]; fsdv_i[bi] = fsdv_i[k]; fsdv_v[k] = bv; fsdv_i[k] = bid; }
                int rid = 0;
                if (bid >= 0 && bid < dv_n) {
                    int5 dvc = {bid, 0, 0, 0, 0};
                    rid = s_i32_ld_g((__global__ int*)gen_addr(dvc, dv_ids));
                }
                fsdv_i[k] = rid;
                vc = v_i32_sel_eq_i32_b(ilanes, k, rid, vc);
                vu = v_f32_sel_eq_i32_b(ilanes, k, bv, vu);
            }
        }

        int5 dc = {0, d, 0, 0, 0};
        v_i32_st_tnsr(dc, cands_out, vc);
        v_f32_st_tnsr(dc, unary_out, vu);

        int5 hc0 = {0, s, 0, 0, 0}, hc1 = {128, s, 0, 0, 0};
        const float64_pair_t hp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_proj, SW_L0CS));
        const float64_pair_t hp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_proj, SW_L0CS));

        int cid0 = fsdv_i[0];
        if (cid0 < 0 || cid0 >= vocab) cid0 = 0;
        int5 sc0 = {0, cid0, 0, 0, 0}, sc1 = {128, cid0, 0, 0, 0};
        bfloat128 b0 = v_bf16_ld_tnsr_b(sc0, succ_cb, SW_L0CS);
        bfloat128 b1 = v_bf16_ld_tnsr_b(sc1, succ_cb, SW_L0CS);

        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            bfloat128 nb0 = b0, nb1 = b1;
            if (k + 1 < 16) {
                int ncid = fsdv_i[k + 1];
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
