// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill Rolling-SRAM FP8 Causal Tile-Max DSA Lightning Indexer Scorer (I16 monotonic keys!).
//   - SLM-caches pre-multiplied weights (ikw * weights_scale * iq_sc) ONCE per tile (64x fewer scalar loads!).
//   - 2-token x 2-key-half (128 keys/wi) pipelined head loop + full_vis fast path + bank staggering.
//   - Applies positive per-key scale ik_sc[s] ONCE per tile and writes interleaved monotonic int16 BF16 keys.
//   - Reads s_off from pos0[1 + s_slot] (SW_L0CD) -> ZERO TPC SRF patching per chunk!
//
// Tensors (dim 0 fastest):
//   scores_4h  f32  [S_sub, 4, T_sub]   (SRAM, S_sub in {4096, 8192})
//   ikw        bf16 [132, T]            (HBM)
//   iq_sc      f32  [4, T]              (HBM)
//   ik_sc      f32  [cap]               (HBM)
//   pos0       i32  [16]                (pos0[0] = pos0, pos0[1 + s_slot] = s_off)
//   tile_isc   i16  [S_stride, N_TILES] (HBM, monotonic BF16 keys)
// Scalar params: weights_scale, s_slot, t_off, tile_out_base, qt.
// Index space: [(S_sub / 128) * (T_sub / qt)].

__local__ float tm_f8_w[128];  // 32 tokens x 4 heads = 128 floats (512 B SLM)

static inline short128 tmf8_pack_keys128(float64 lo, float64 hi)
{
    float64_pair_t pr;
    pr.v1 = lo;
    pr.v2 = hi;
    const short128 s  = as_short128(v_convert_f32_to_bf16_all_b(pr));
    const short128 nk = as_short128(as_ushort128(s) ^ (ushort128)0x7FFFu);
    short128 k = v_i16_sel_less_i16_b(s, (short128)0, nk, s);
    return v_i16_max_b(v_i16_min_b(k, (short128)32639), (short128)(-32641));
}

void main(tensor scores_4h, tensor ikw, tensor iq_sc, tensor ik_sc, tensor pos0, tensor tile_isc,
          float weights_scale, int s_slot, int t_off, int tile_out_base, int qt)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_sub  = get_dim_size(scores_4h, 0);
    const int n_sg   = S_sub >> 7;
    const int sg_sh  = (S_sub == 8192) ? 6 : 5;
    int5 pc0 = {0, 0, 0, 0, 0};
    int5 pcs = {1 + s_slot, 0, 0, 0, 0};
    int5 pca = {15, 0, 0, 0, 0};
    const int p0    = s_i32_ld_g((__global__ int*)gen_addr(pc0, pos0), SW_L0CD);
    const int s_off = s_i32_ld_g((__global__ int*)gen_addr(pcs, pos0), SW_L0CD);
    const int avail = s_i32_ld_g((__global__ int*)gen_addr(pca, pos0), SW_L0CD);

    const int64 lanes    = (int64)read_lane_id_4b_b();
    const float64 neg_inf = (float64)(-1.0e30f);
    const short128 neg_key = (short128)(-32641);

    int cached_ti = -1;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int ti_sub = wi >> sg_sh;
        const int sg_raw = wi & (n_sg - 1);
        const int sg     = (sg_raw + ((ti_sub * 17) & (n_sg - 1))) & (n_sg - 1);
        const int j0     = sg << 7;
        const int j1     = j0 + 64;
        const int gj0    = s_off + j0;
        const int gj1    = gj0 + 64;
        const int t0_sub = ti_sub * qt;
        const int t0_gl  = t_off + t0_sub;
        const int ti_out = tile_out_base + ti_sub;

        int5 oc = {gj0, ti_out, 0, 0, 0};
        const int q_rem = avail - p0 - t0_gl;
        const int q_lim = (q_rem < qt) ? q_rem : qt;
        const int tile_lim = p0 + t0_gl + q_lim;
        if (q_lim <= 0 || gj0 >= tile_lim) {
            v_i16_st_tnsr(oc, tile_isc, neg_key);
            continue;
        }

        if (ti_sub != cached_ti) {
            #pragma loop_unroll(1)
            for (int lt = 0; lt < q_lim; ++lt) {
                const int t_gl = t0_gl + lt;
                int5 wc = {128, t_gl, 0, 0, 0};
                int5 qc = {0,   t_gl, 0, 0, 0};
                tm_f8_w[(lt << 2) + 0] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc));
                wc[0] = 129; qc[0] = 1;
                tm_f8_w[(lt << 2) + 1] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc));
                wc[0] = 130; qc[0] = 2;
                tm_f8_w[(lt << 2) + 2] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc));
                wc[0] = 131; qc[0] = 3;
                tm_f8_w[(lt << 2) + 3] = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(wc, ikw)) * weights_scale *
                                         s_f32_ld_g((__global__ float*)gen_addr(qc, iq_sc));
            }
            cached_ti = ti_sub;
        }

        int5 kc0 = {gj0, 0, 0, 0, 0}, kc1 = {gj1, 0, 0, 0, 0};
        const float64 ksc0 = v_f32_ld_tnsr_b(kc0, ik_sc, SW_L0CS);
        const float64 ksc1 = v_f32_ld_tnsr_b(kc1, ik_sc, SW_L0CS);

        float64 vmax_lo = neg_inf, vmax_hi = neg_inf;
        const int full_vis = (q_lim == qt) && (gj0 + 128 <= p0 + t0_gl + 1);

        if (full_vis) {
            float64 vlo0 = neg_inf, vhi0 = neg_inf, vlo1 = neg_inf, vhi1 = neg_inf;
            const int lt_rot = (qt == 32) ? ((ti_sub & 3) << 3) : 0;
            #pragma loop_unroll(1)
            for (int li = 0; li < qt; li += 2) {
                const int lt = (qt == 32) ? ((li + lt_rot) & 31) : li;
                const int t0 = t0_sub + lt;
                const int wb = lt << 2;

                int5 c0a = {j0, 0, t0 + 0, 0, 0}, c0b = {j1, 0, t0 + 0, 0, 0};
                int5 c1a = {j0, 0, t0 + 1, 0, 0}, c1b = {j1, 0, t0 + 1, 0, 0};
                float64 r0 = v_f32_ld_tnsr_b(c0a, scores_4h, SW_L0CS);
                float64 r1 = v_f32_ld_tnsr_b(c0b, scores_4h, SW_L0CS);
                float64 r2 = v_f32_ld_tnsr_b(c1a, scores_4h, SW_L0CS);
                float64 r3 = v_f32_ld_tnsr_b(c1b, scores_4h, SW_L0CS);

                c0a[1] = 1; c0b[1] = 1; c1a[1] = 1; c1b[1] = 1;
                float64 n0 = v_f32_ld_tnsr_b(c0a, scores_4h, SW_L0CS);
                float64 n1 = v_f32_ld_tnsr_b(c0b, scores_4h, SW_L0CS);
                float64 n2 = v_f32_ld_tnsr_b(c1a, scores_4h, SW_L0CS);
                float64 n3 = v_f32_ld_tnsr_b(c1b, scores_4h, SW_L0CS);

                const float w00 = tm_f8_w[wb + 0], w10 = tm_f8_w[wb + 4];
                float64 a0 = v_f32_max_b(r0, 0.0f) * w00;
                float64 a1 = v_f32_max_b(r1, 0.0f) * w00;
                float64 a2 = v_f32_max_b(r2, 0.0f) * w10;
                float64 a3 = v_f32_max_b(r3, 0.0f) * w10;

                c0a[1] = 2; c0b[1] = 2; c1a[1] = 2; c1b[1] = 2;
                r0 = v_f32_ld_tnsr_b(c0a, scores_4h, SW_L0CS);
                r1 = v_f32_ld_tnsr_b(c0b, scores_4h, SW_L0CS);
                r2 = v_f32_ld_tnsr_b(c1a, scores_4h, SW_L0CS);
                r3 = v_f32_ld_tnsr_b(c1b, scores_4h, SW_L0CS);

                const float w01 = tm_f8_w[wb + 1], w11 = tm_f8_w[wb + 5];
                a0 = v_f32_mac_b(v_f32_max_b(n0, 0.0f), w01, a0);
                a1 = v_f32_mac_b(v_f32_max_b(n1, 0.0f), w01, a1);
                a2 = v_f32_mac_b(v_f32_max_b(n2, 0.0f), w11, a2);
                a3 = v_f32_mac_b(v_f32_max_b(n3, 0.0f), w11, a3);

                c0a[1] = 3; c0b[1] = 3; c1a[1] = 3; c1b[1] = 3;
                n0 = v_f32_ld_tnsr_b(c0a, scores_4h, SW_L0CS);
                n1 = v_f32_ld_tnsr_b(c0b, scores_4h, SW_L0CS);
                n2 = v_f32_ld_tnsr_b(c1a, scores_4h, SW_L0CS);
                n3 = v_f32_ld_tnsr_b(c1b, scores_4h, SW_L0CS);

                const float w02 = tm_f8_w[wb + 2], w12 = tm_f8_w[wb + 6];
                a0 = v_f32_mac_b(v_f32_max_b(r0, 0.0f), w02, a0);
                a1 = v_f32_mac_b(v_f32_max_b(r1, 0.0f), w02, a1);
                a2 = v_f32_mac_b(v_f32_max_b(r2, 0.0f), w12, a2);
                a3 = v_f32_mac_b(v_f32_max_b(r3, 0.0f), w12, a3);

                const float w03 = tm_f8_w[wb + 3], w13 = tm_f8_w[wb + 7];
                a0 = v_f32_mac_b(v_f32_max_b(n0, 0.0f), w03, a0);
                a1 = v_f32_mac_b(v_f32_max_b(n1, 0.0f), w03, a1);
                a2 = v_f32_mac_b(v_f32_max_b(n2, 0.0f), w13, a2);
                a3 = v_f32_mac_b(v_f32_max_b(n3, 0.0f), w13, a3);

                vlo0 = v_f32_max_b(vlo0, a0);
                vhi0 = v_f32_max_b(vhi0, a1);
                vlo1 = v_f32_max_b(vlo1, a2);
                vhi1 = v_f32_max_b(vhi1, a3);
            }
            vmax_lo = v_f32_max_b(vlo0, vlo1) * ksc0;
            vmax_hi = v_f32_max_b(vhi0, vhi1) * ksc1;
        } else {
            const int64 jidx0 = lanes + gj0;
            const int64 jidx1 = lanes + gj1;
            #pragma loop_unroll(1)
            for (int lt = 0; lt < q_lim; ++lt) {
                const int lim = p0 + t0_gl + lt + 1;
                if (gj0 >= lim) continue;
                const int t_sub = t0_sub + lt;
                const int wb = lt << 2;
                const float w0 = tm_f8_w[wb + 0], w1 = tm_f8_w[wb + 1], w2 = tm_f8_w[wb + 2], w3 = tm_f8_w[wb + 3];
                int5 s0 = {j0, 0, t_sub, 0, 0}, s1 = {j0, 1, t_sub, 0, 0};
                int5 s2 = {j0, 2, t_sub, 0, 0}, s3 = {j0, 3, t_sub, 0, 0};
                const float64 r0 = v_f32_ld_tnsr_b(s0, scores_4h, SW_L0CS);
                const float64 r1 = v_f32_ld_tnsr_b(s1, scores_4h, SW_L0CS);
                const float64 r2 = v_f32_ld_tnsr_b(s2, scores_4h, SW_L0CS);
                const float64 r3 = v_f32_ld_tnsr_b(s3, scores_4h, SW_L0CS);
                float64 acc0 = v_f32_max_b(r0, 0.0f) * w0;
                acc0 = v_f32_mac_b(v_f32_max_b(r1, 0.0f), w1, acc0);
                acc0 = v_f32_mac_b(v_f32_max_b(r2, 0.0f), w2, acc0);
                acc0 = v_f32_mac_b(v_f32_max_b(r3, 0.0f), w3, acc0);
                if (gj0 + 64 > lim) acc0 = v_f32_sel_less_i32_b(jidx0, lim, acc0, neg_inf);
                vmax_lo = v_f32_max_b(vmax_lo, acc0);

                if (gj1 < lim) {
                    int5 u0 = {j1, 0, t_sub, 0, 0}, u1 = {j1, 1, t_sub, 0, 0};
                    int5 u2 = {j1, 2, t_sub, 0, 0}, u3 = {j1, 3, t_sub, 0, 0};
                    const float64 q0 = v_f32_ld_tnsr_b(u0, scores_4h, SW_L0CS);
                    const float64 q1 = v_f32_ld_tnsr_b(u1, scores_4h, SW_L0CS);
                    const float64 q2 = v_f32_ld_tnsr_b(u2, scores_4h, SW_L0CS);
                    const float64 q3 = v_f32_ld_tnsr_b(u3, scores_4h, SW_L0CS);
                    float64 acc1 = v_f32_max_b(q0, 0.0f) * w0;
                    acc1 = v_f32_mac_b(v_f32_max_b(q1, 0.0f), w1, acc1);
                    acc1 = v_f32_mac_b(v_f32_max_b(q2, 0.0f), w2, acc1);
                    acc1 = v_f32_mac_b(v_f32_max_b(q3, 0.0f), w3, acc1);
                    if (gj1 + 64 > lim) acc1 = v_f32_sel_less_i32_b(jidx1, lim, acc1, neg_inf);
                    vmax_hi = v_f32_max_b(vmax_hi, acc1);
                }
            }
            vmax_lo = (gj0 + 64 > tile_lim) ? v_f32_sel_less_i32_b(jidx0, tile_lim, vmax_lo * ksc0, neg_inf) : (vmax_lo * ksc0);
            vmax_hi = (gj1 >= tile_lim) ? neg_inf
                    : ((gj1 + 64 > tile_lim) ? v_f32_sel_less_i32_b(jidx1, tile_lim, vmax_hi * ksc1, neg_inf) : (vmax_hi * ksc1));
        }
        v_i16_st_tnsr(oc, tile_isc, tmf8_pack_keys128(vmax_lo, vmax_hi));
    }
}
