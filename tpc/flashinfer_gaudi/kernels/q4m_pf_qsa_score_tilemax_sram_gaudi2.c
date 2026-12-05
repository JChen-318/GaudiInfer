// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Prefill Rolling-SRAM Fused BF16 Indexer Scorer + Tile-Max -> Direct BF16/i16 tile_bsc (ZERO sc4 HBM traffic!):
//   Reads scores_4h [NB_sub, 4, T_sub] directly from Gaudi2 on-chip SRAM and writes directly into
//   tile_bsc[blk_off + b, tile_off + u] as raw BF16 (reinterpreted as signed i16 in [0..32639] for valid
//   ReLU-sum scores >= 0, and -1 (0xFFFF) for causal-masked/invalid blocks)!
//   Eliminates BF16->F32 unpack + halves tile_bsc HBM footprint (32 MiB -> 16 MiB @ 1M) + flat 1D TPC grid!
// Tensors (dim 0 fastest):
//   scores_4h  bf16 [NB_sub, 4, T_sub]   (SRAM! NB_sub % 128 == 0, T_sub = n_tiles_sub << q_sh)
//   pos0       i32  [1]                  (HBM)
//   blk_off_t  i32  [1]                  (HBM, scalar blk_off = k * NB_sub)
//   tile_bsc   bf16 [NB_tot, N_TILES]    (HBM, directly indexed at {b0_l + blk_off, tile_off + u})
// Index space: [(NB_sub / 128) * n_tiles_sub] (flat 1D for ~98% 24-TPC load balance!).
// Params (SRFs): row_off (i32), tile_off (i32), t_step (i32: 1/2/4/8), q_sh (i32: 5/6/7/8).

void main(tensor scores_4h, tensor pos0, tensor blk_off_t, tensor tile_bsc,
          int row_off, int tile_off, int t_step, int q_sh)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 pc = {0, 0, 0, 0, 0};
    const int p0      = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0)) + row_off;
    const int blk_off = s_i32_ld_g((__global__ int*)gen_addr(pc, blk_off_t));
    const int nb_grp  = get_dim_size(scores_4h, 0) >> 7;  // 32 (for 4096) or 64 (for 8192)
    const int nb_sh   = (nb_grp == 64) ? 6 : 5;
    const int nb_msk  = nb_grp - 1;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 even_off = lanes << 1;
    const int64 odd_off  = even_off + 1;
    const bfloat128 zb   = (bfloat128)(bf16)0.0f;
    const bfloat128 inv_v = as_bfloat128((short128)(-1));
    const int Q_T = 1 << q_sh;

    #pragma loop_unroll(1)
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int u  = idx >> nb_sh;
        const int bg = idx & nb_msk;
        const int U    = tile_off + u;
        const int t0_l = u << q_sh;
        const int t0_g = U << q_sh;
        const int max_valid_nb = (p0 + (t0_g + Q_T) * t_step) >> 2;
        const int min_valid_nb = (p0 + t0_g * t_step + 1) >> 2;
        const int b0_l = bg << 7;
        const int b0   = b0_l + blk_off;

        if (b0 >= max_valid_nb) {
            int5 o0 = {b0, U, 0, 0, 0};
            v_bf16_st_tnsr(o0, tile_bsc, inv_v);
            continue;
        }
        const int all_valid = (b0 + 128 <= min_valid_nb);

        int5 s0 = {b0_l, 0, t0_l, 0, 0}, s1 = {b0_l, 1, t0_l, 0, 0};
        int5 s2 = {b0_l, 2, t0_l, 0, 0}, s3 = {b0_l, 3, t0_l, 0, 0};
        bfloat128 h0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
        bfloat128 h1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
        bfloat128 h2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
        bfloat128 h3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);

        if (all_valid) {
            bfloat128 mb0 = zb, mb1 = zb;
            #pragma loop_unroll(1)
            for (int lt = 0; lt < Q_T - 2; lt += 2) {
                const int t1 = t0_l + lt + 1;
                s0[2] = t1; s1[2] = t1; s2[2] = t1; s3[2] = t1;
                const bfloat128 n0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                const bfloat128 n1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                const bfloat128 n2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                const bfloat128 n3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                const bfloat128 v0 = (v_bf16_max_b(h0, zb) + v_bf16_max_b(h1, zb)) +
                                     (v_bf16_max_b(h2, zb) + v_bf16_max_b(h3, zb));
                mb0 = v_bf16_max_b(mb0, v0);
                const int t2 = t0_l + lt + 2;
                s0[2] = t2; s1[2] = t2; s2[2] = t2; s3[2] = t2;
                h0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                h1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                h2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                h3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                const bfloat128 v1 = (v_bf16_max_b(n0, zb) + v_bf16_max_b(n1, zb)) +
                                     (v_bf16_max_b(n2, zb) + v_bf16_max_b(n3, zb));
                mb1 = v_bf16_max_b(mb1, v1);
            }
            const int tl = t0_l + Q_T - 1;
            s0[2] = tl; s1[2] = tl; s2[2] = tl; s3[2] = tl;
            const bfloat128 n0 = v_bf16_ld_tnsr_b(s0, scores_4h, SW_L0CS);
            const bfloat128 n1 = v_bf16_ld_tnsr_b(s1, scores_4h, SW_L0CS);
            const bfloat128 n2 = v_bf16_ld_tnsr_b(s2, scores_4h, SW_L0CS);
            const bfloat128 n3 = v_bf16_ld_tnsr_b(s3, scores_4h, SW_L0CS);
            mb0 = v_bf16_max_b(mb0, (v_bf16_max_b(h0, zb) + v_bf16_max_b(h1, zb)) +
                                    (v_bf16_max_b(h2, zb) + v_bf16_max_b(h3, zb)));
            mb1 = v_bf16_max_b(mb1, (v_bf16_max_b(n0, zb) + v_bf16_max_b(n1, zb)) +
                                    (v_bf16_max_b(n2, zb) + v_bf16_max_b(n3, zb)));
            // Clamp +inf (0x7F80) to max finite BF16 (0x7F7F = 32639) so signed i16 is always in [0..32639]!
            const short128 mb_i = v_i16_min_b(as_short128(v_bf16_max_b(mb0, mb1)), (short128)0x7F7F);
            int5 o0 = {b0, U, 0, 0, 0};
            v_bf16_st_tnsr(o0, tile_bsc, as_bfloat128(mb_i));
            continue;
        }

        const int64 be = even_off + b0;
        const int64 bo = odd_off  + b0;
        float64 me = (float64)(-1.0e30f), mo = (float64)(-1.0e30f);
        #pragma loop_unroll(1)
        for (int lt = 0; lt < Q_T; ++lt) {
            bfloat128 nh0 = h0, nh1 = h1, nh2 = h2, nh3 = h3;
            if (lt + 1 < Q_T) {
                const int nt = t0_l + lt + 1;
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
            const int vnb = (p0 + (t0_g + lt) * t_step + 1) >> 2;
            const float64 ve = v_f32_sel_less_i32_b(be, vnb, (f0.v1 + f1.v1) + (f2.v1 + f3.v1), -1.0e30f);
            const float64 vo = v_f32_sel_less_i32_b(bo, vnb, (f0.v2 + f1.v2) + (f2.v2 + f3.v2), -1.0e30f);
            me = v_f32_max_b(me, ve);
            mo = v_f32_max_b(mo, vo);
            h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
        }
        const float64_pair_t sp = {v_f32_sel_less_f32_b(me, 0.0f, -1.0f, me),
                                   v_f32_sel_less_f32_b(mo, 0.0f, -1.0f, mo)};
        const bfloat128 b_lin = v_convert_f32_to_bf16_all_b(sp);
        // Any lane < 0.0f (or >= max_valid_nb) maps to signed i16(-1); valid lanes clamped to [0..0x7F7F]!
        const short128 s_raw = as_short128(b_lin);
        short128 s_out = v_i16_sel_less_i16_b(s_raw, (short128)0, (short128)(-1), v_i16_min_b(s_raw, (short128)0x7F7F));
        const int rem_v = max_valid_nb - b0;
        if (rem_v < 128) {
            s_out = v_i16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)rem_v, s_out, (short128)(-1));
        }
        int5 o0 = {b0, U, 0, 0, 0};
        v_bf16_st_tnsr(o0, tile_bsc, as_bfloat128(s_out));
    }
}
