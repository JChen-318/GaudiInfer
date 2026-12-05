// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe QSA Fused BF16 Indexer Scorer + 128/256-Row Tile-Max (ZERO bsc HBM write/read, 2x smaller sc4!):
//   tile_bsc[b, u] = max_{lt=0..Q_T-1} ((b < (pos0 + row_off + u*Q_T + lt + 1) / 4)
//                                      ? (sum_{h=0..3} ReLU(scores_4h[b, h, u*Q_T + lt])) * (1/sqrt(128)) : -1e30f)
// Tensors (dim 0 fastest):
//   scores_4h  bf16 [NB, 4, T_sub]    (NB % 128 == 0, T_sub % Q_T == 0, Q_T in {128, 256})
//   pos0       i32  [1]
//   tile_bsc   f32  [NB, T_sub / Q_T]
// Index space: [NB / 128, T_sub / Q_T]. Params: row_off (i32), blk_off (i32).

static inline float64_pair_t q4tm_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

void main(tensor scores_4h, tensor pos0, tensor tile_bsc, int row_off, int blk_off)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int t_step = (row_off < 0) ? 2 : 1;
    const int r_off  = (row_off < 0) ? 0 : row_off;
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) + r_off;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 even_off = lanes << 1;
    const int64 odd_off  = even_off + 1;
    const float scale = 0.08838834764831845f;
    const bfloat128 zb = (bfloat128)(bf16)0.0f;

    const int T_sub = get_dim_size(scores_4h, 2);
    const int N_T   = get_dim_size(tile_bsc, 1);
    const int q_sh  = (T_sub == (N_T << 8)) ? 8 : 7;
    const int Q_T   = 1 << q_sh;

    #pragma loop_unroll(1)
    for (int u = start[1]; u < end[1]; ++u) {
        const int t0 = u << q_sh;
        #pragma loop_unroll(1)
        for (int bg = start[0]; bg < end[0]; ++bg) {
            const int b0_l = bg << 7;
            const int b0   = b0_l + blk_off;
            const int64 be = even_off + b0;
            const int64 bo = odd_off  + b0;
            // Fast path: if entire 128-block chunk is beyond the last row of this tile, emit -1e30f directly!
            const int max_valid_nb = (p0 + (t0 + Q_T) * t_step) >> 2;
            if (b0 >= max_valid_nb) {
                int5 o0 = {b0_l, u, 0, 0, 0}, o1 = {b0_l + 64, u, 0, 0, 0};
                v_f32_st_tnsr(o0, tile_bsc, (float64)(-1.0e30f));
                v_f32_st_tnsr(o1, tile_bsc, (float64)(-1.0e30f));
                continue;
            }
            const int min_valid_nb = (p0 + t0 * t_step + 1) >> 2;
            const int all_valid = (b0 + 128 <= min_valid_nb);

            int5 s0 = {b0_l, 0, t0, 0, 0}, s1 = {b0_l, 1, t0, 0, 0};
            int5 s2 = {b0_l, 2, t0, 0, 0}, s3 = {b0_l, 3, t0, 0, 0};
            bfloat128 h0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
            bfloat128 h1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
            bfloat128 h2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
            bfloat128 h3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);

            if (all_valid) {
                // Fast branchless 128-lane native BF16 ReLU-sum + max (ZERO F32 converts inside Q_T loop!)
                bfloat128 mb0 = zb, mb1 = zb;
                #pragma loop_unroll(1)
                for (int lt = 0; lt < Q_T - 2; lt += 2) {
                    const int t1 = t0 + lt + 1;
                    s0[2] = t1; s1[2] = t1; s2[2] = t1; s3[2] = t1;
                    const bfloat128 n0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                    const bfloat128 n1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                    const bfloat128 n2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                    const bfloat128 n3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                    const bfloat128 v0 = (v_bf16_max_b(h0, zb) + v_bf16_max_b(h1, zb)) +
                                         (v_bf16_max_b(h2, zb) + v_bf16_max_b(h3, zb));
                    mb0 = v_bf16_max_b(mb0, v0);
                    const int t2 = t0 + lt + 2;
                    s0[2] = t2; s1[2] = t2; s2[2] = t2; s3[2] = t2;
                    h0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                    h1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                    h2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                    h3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                    const bfloat128 v1 = (v_bf16_max_b(n0, zb) + v_bf16_max_b(n1, zb)) +
                                         (v_bf16_max_b(n2, zb) + v_bf16_max_b(n3, zb));
                    mb1 = v_bf16_max_b(mb1, v1);
                }
                const int tl = t0 + Q_T - 1;
                s0[2] = tl; s1[2] = tl; s2[2] = tl; s3[2] = tl;
                const bfloat128 n0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                const bfloat128 n1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                const bfloat128 n2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                const bfloat128 n3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                mb0 = v_bf16_max_b(mb0, (v_bf16_max_b(h0, zb) + v_bf16_max_b(h1, zb)) +
                                        (v_bf16_max_b(h2, zb) + v_bf16_max_b(h3, zb)));
                mb1 = v_bf16_max_b(mb1, (v_bf16_max_b(n0, zb) + v_bf16_max_b(n1, zb)) +
                                        (v_bf16_max_b(n2, zb) + v_bf16_max_b(n3, zb)));
                const float64_pair_t lin = q4tm_bf16_to_f32_linear(v_bf16_max_b(mb0, mb1));
                int5 o0 = {b0_l, u, 0, 0, 0}, o1 = {b0_l + 64, u, 0, 0, 0};
                v_f32_st_tnsr(o0, tile_bsc, lin.v1 * scale);
                v_f32_st_tnsr(o1, tile_bsc, lin.v2 * scale);
                continue;
            }

            float64 me = (float64)(-1.0e30f), mo = (float64)(-1.0e30f);
            #pragma loop_unroll(1)
            for (int lt = 0; lt < Q_T; ++lt) {
                bfloat128 nh0 = h0, nh1 = h1, nh2 = h2, nh3 = h3;
                if (lt + 1 < Q_T) {
                    const int nt = t0 + lt + 1;
                    s0[2] = nt; s1[2] = nt; s2[2] = nt; s3[2] = nt;
                    nh0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                    nh1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                    nh2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                    nh3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                }
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(h0, zb));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(h1, zb));
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(h2, zb));
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(h3, zb));
                const int vnb = (p0 + (t0 + lt) * t_step + 1) >> 2;
                const float64 ve = v_f32_sel_less_i32_b(be, vnb, (f0.v1 + f1.v1) + (f2.v1 + f3.v1), -1.0e30f);
                const float64 vo = v_f32_sel_less_i32_b(bo, vnb, (f0.v2 + f1.v2) + (f2.v2 + f3.v2), -1.0e30f);
                me = v_f32_max_b(me, ve);
                mo = v_f32_max_b(mo, vo);
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            }
            const float64_pair_t sp = {v_f32_sel_less_f32_b(me, 0.0f, -1.0e30f, me * scale),
                                       v_f32_sel_less_f32_b(mo, 0.0f, -1.0e30f, mo * scale)};
            const float64_pair_t lin = q4tm_bf16_to_f32_linear(v_convert_f32_to_bf16_all_b(sp));
            int5 o0 = {b0_l, u, 0, 0, 0}, o1 = {b0_l + 64, u, 0, 0, 0};
            v_f32_st_tnsr(o0, tile_bsc, v_f32_sel_less_i32_b(lanes + b0,      max_valid_nb, lin.v1, -1.0e30f));
            v_f32_st_tnsr(o1, tile_bsc, v_f32_sel_less_i32_b(lanes + b0 + 64, max_valid_nb, lin.v2, -1.0e30f));
        }
    }
}
