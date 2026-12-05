// SPDX-License-Identifier: Apache-2.0
// Qwen3.5/3.8-27B Direct Chained Top-8 Exact BF16 Rerank + Argmax (ZERO VRF->SRF crossing, ZERO cache_flush!):
//   - Scans 384 FP8 candidate (val, idx) pairs from SRAM using scalar loads -> exact Top-8 candidate vocab IDs.
//   - Loads x_norm[:, r] (H=5120 BF16 = 10 KiB) once into VLM.
//   - Computes exact F32 dot product dot(x_norm[r], lm_head[cand[k]]) for k=0..7 using 4-way v_bf16_mac_acc32_b.
//   - Pure VPU butterfly argmax over lanes 0..7 -> aligned 256B vector store (lane 0 = exact argmax vocab ID!).
// Tensors (dim 0 fastest):
//   0 part_val   f32  [128, 3, T]      (in SRAM)
//   1 part_idx   i32  [128, 3, T]      (in SRAM)
//   2 x_norm     bf16 [H=5120, T]      (in SRAM)
//   3 lm_head    bf16 [H=5120, V]      (in HBM)
//   4 argmax_out i32  [64, T]          (in HBM; lane 0 = exact argmax ID)
// Index space: [T]. Params: none.

static inline float64 rr_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x);
    x += v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

__local__ bfloat128 rr_x[64];

void main(tensor part_val, tensor part_idx, tensor x_norm, tensor lm_head, tensor argmax_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(x_norm, 0);
    const int tiles = H >> 7;  // H=5120 -> 40 (multiple of 4)

    const int64 lanes = (int64)read_lane_id_4b_b();
    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int r = start[0]; r < end[0]; ++r) {
        // 1. Scalar Top-8 selection over 384 candidates in SRAM (zero L1D dirty, ~0.3 us!)
        float tv[8];
        int ti[8];
        #pragma loop_unroll(8)
        for (int k = 0; k < 8; ++k) { tv[k] = -3.402823466e+38f; ti[k] = 0; }

        for (int p = 0; p < 3; ++p) {
            for (int j = 0; j < 128; ++j) {
                int5 cc = {j, p, r, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(cc, part_val));
                if (v >= tv[7]) {
                    const int id = s_i32_ld_g((__global__ int*)gen_addr(cc, part_idx));
                    if (v > tv[7] || id < ti[7]) {
                        int pos = 7;
                        while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && id < ti[pos - 1]))) {
                            tv[pos] = tv[pos - 1];
                            ti[pos] = ti[pos - 1];
                            --pos;
                        }
                        tv[pos] = v;
                        ti[pos] = id;
                    }
                }
            }
        }

        // 2. Stage x_norm[:, r] (40 vectors = 10 KiB) once into VLM
        #pragma loop_unroll(1)
        for (int t = 0; t < tiles; t += 4) {
            int5 xc0 = {(t + 0) << 7, r, 0, 0, 0};
            int5 xc1 = {(t + 1) << 7, r, 0, 0, 0};
            int5 xc2 = {(t + 2) << 7, r, 0, 0, 0};
            int5 xc3 = {(t + 3) << 7, r, 0, 0, 0};
            rr_x[t + 0] = v_bf16_ld_tnsr_b(xc0, x_norm);
            rr_x[t + 1] = v_bf16_ld_tnsr_b(xc1, x_norm);
            rr_x[t + 2] = v_bf16_ld_tnsr_b(xc2, x_norm);
            rr_x[t + 3] = v_bf16_ld_tnsr_b(xc3, x_norm);
        }

        // 3. Exact BF16 -> F32 dot product for each of the 8 candidates
        float64 dots = -3.402823466e+38f;
        int64 cids = 0;
        for (int k = 0; k < 8; ++k) {
            const int cid = ti[k];
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            #pragma loop_unroll(1)
            for (int t = 0; t < tiles; t += 4) {
                int5 wc0 = {(t + 0) << 7, cid, 0, 0, 0};
                int5 wc1 = {(t + 1) << 7, cid, 0, 0, 0};
                int5 wc2 = {(t + 2) << 7, cid, 0, 0, 0};
                int5 wc3 = {(t + 3) << 7, cid, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, lm_head, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, lm_head, SW_L0CS);
                const bfloat128 w2 = v_bf16_ld_tnsr_b(wc2, lm_head, SW_L0CS);
                const bfloat128 w3 = v_bf16_ld_tnsr_b(wc3, lm_head, SW_L0CS);
                a0 = v_bf16_mac_acc32_b(rr_x[t + 0], w0, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(rr_x[t + 1], w1, a1, (e_no_negation) << 1);
                a2 = v_bf16_mac_acc32_b(rr_x[t + 2], w2, a2, (e_no_negation) << 1);
                a3 = v_bf16_mac_acc32_b(rr_x[t + 3], w3, a3, (e_no_negation) << 1);
            }
            const float64 s01 = (a0.v1 + a0.v2) + (a1.v1 + a1.v2);
            const float64 s23 = (a2.v1 + a2.v2) + (a3.v1 + a3.v2);
            const float64 dt = rr_sum64(s01 + s23, c4, c2, c1);
            const bool64 mk = v_i32_cmp_eq_b(lanes, k);
            dots = v_f32_mov_vb(dt, 0, dots, mk, 0);
            cids = v_i32_mov_vb((int64)cid, 0, cids, mk, 0);
        }

        // 4. Pure VPU butterfly argmax over lanes 0..7 (exact smallest-k tie breaking!)
        float64 bv = dots;
        int64 bi = cids;
        int64 bk = lanes;
        {
            const float64 bvp = v_f32_shuffle_b(bv, c4, 0, bv);
            const int64 bip = v_i32_shuffle_b(bi, c4, 0, bi);
            const int64 bkp = v_i32_shuffle_b(bk, c4, 0, bk);
            const bool64 tp = v_f32_cmp_grt_b(bvp, bv) | (v_f32_cmp_eq_b(bvp, bv) & v_i32_cmp_less_b(bkp, bk));
            bv = v_f32_mov_vb(bvp, 0, bv, tp, 0);
            bi = v_i32_mov_vb(bip, 0, bi, tp, 0);
            bk = v_i32_mov_vb(bkp, 0, bk, tp, 0);
        }
        {
            const float64 bvp = v_f32_shuffle_b(bv, c2, 0, bv);
            const int64 bip = v_i32_shuffle_b(bi, c2, 0, bi);
            const int64 bkp = v_i32_shuffle_b(bk, c2, 0, bk);
            const bool64 tp = v_f32_cmp_grt_b(bvp, bv) | (v_f32_cmp_eq_b(bvp, bv) & v_i32_cmp_less_b(bkp, bk));
            bv = v_f32_mov_vb(bvp, 0, bv, tp, 0);
            bi = v_i32_mov_vb(bip, 0, bi, tp, 0);
            bk = v_i32_mov_vb(bkp, 0, bk, tp, 0);
        }
        {
            const float64 bvp = v_f32_shuffle_b(bv, c1, 0, bv);
            const int64 bip = v_i32_shuffle_b(bi, c1, 0, bi);
            const int64 bkp = v_i32_shuffle_b(bk, c1, 0, bk);
            const bool64 tp = v_f32_cmp_grt_b(bvp, bv) | (v_f32_cmp_eq_b(bvp, bv) & v_i32_cmp_less_b(bkp, bk));
            bv = v_f32_mov_vb(bvp, 0, bv, tp, 0);
            bi = v_i32_mov_vb(bip, 0, bi, tp, 0);
            bk = v_i32_mov_vb(bkp, 0, bk, tp, 0);
        }

        int5 oc = {0, r, 0, 0, 0};
        v_i32_st_tnsr(oc, argmax_out, bi);
    }
}
