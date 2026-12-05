// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Direct Prefill SRAM-Resident GDN State Update (Even/Odd Native FP32 SRAM Layout -> 4-op/row inner loop!!):
//   mode == 0 (INIT, 1x/layer): linear S_hbm [128,128,32] -> exact FP32 even/odd S_eo (SRAM) + exact linear BF16 Sb_out (SRAM)
//   mode == 1 (STEP, 128x/layer): S_eo = S_eo * gl_i[h] + f32(ds_bf16) (in-place SRAM!) + Sb_out = bf16(S_eo) (SRAM)
//     -> ZERO pack, ZERO unpack! 4 VPU ops per row, 4-row pipelined in 12 TB/s SRAM -> ~0.45 us/step!
//   mode == 2 (FINI, 1x/layer): even/odd S_eo (SRAM) -> exact FP32 linear S_hbm [128,128,32]
// Tensors (dim 0 fastest):
//   S_hbm   f32  [128, 128, 32]
//   S_eo    f32  [128, 128, 32]   (cols 0..63 = even cols 0,2..126; cols 64..127 = odd cols 1,3..127)
//   gl_i    f32  [32]
//   ds      bf16 [128, 128, 32]
//   Sb_out  bf16 [128, 128, 32]
// Index space: [24]. Params: mode (i32: 0=init, 1=step, 2=fini).

__local__ float64 q4gsu_gl_v[4];

void main(tensor S_hbm, tensor S_eo, tensor gl_i, tensor ds, tensor Sb_out, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int HV     = get_dim_size(S_eo, 2);   // 32
    const int TOTAL  = HV << 7;                 // 4096 rows
    const int per    = (TOTAL + 23) / 24;

    if (mode == 1) {
        int5 gc0 = {0, 0, 0, 0, 0};
        const float64 gl_all = v_f32_ld_tnsr_b(gc0, gl_i, SW_L0CS);
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int i0 = tid * per;
            int i1 = i0 + per;
            if (i1 > TOTAL) i1 = TOTAL;
            if (i0 >= i1) continue;
            // Vector-load gl_i via SW_L0CS (bypasses L0D scalar cache -> 0 staleness across SRAM reuse!)
            const int h_lo = i0 >> 7;
            const int h_hi = (i1 - 1) >> 7;
            for (int h = h_lo; h <= h_hi; ++h) {
                q4gsu_gl_v[h - h_lo] = v_broadcast_element_f32(gl_all, h);
            }
            int idx = i0;
            if (idx + 3 < i1) {
                int h0 = idx >> 7, r0 = idx & 127;
                int h1 = (idx + 1) >> 7, r1 = (idx + 1) & 127;
                int h2 = (idx + 2) >> 7, r2 = (idx + 2) & 127;
                int h3 = (idx + 3) >> 7, r3 = (idx + 3) & 127;
                float64 g0 = q4gsu_gl_v[h0 - h_lo], g1 = q4gsu_gl_v[h1 - h_lo];
                float64 g2 = q4gsu_gl_v[h2 - h_lo], g3 = q4gsu_gl_v[h3 - h_lo];
                int5 a0 = {0, r0, h0, 0, 0}, b0 = {64, r0, h0, 0, 0};
                int5 a1 = {0, r1, h1, 0, 0}, b1 = {64, r1, h1, 0, 0};
                int5 a2 = {0, r2, h2, 0, 0}, b2 = {64, r2, h2, 0, 0};
                int5 a3 = {0, r3, h3, 0, 0}, b3 = {64, r3, h3, 0, 0};
                float64 se0 = v_f32_ld_tnsr_b(a0, S_eo, SW_L0CS), so0 = v_f32_ld_tnsr_b(b0, S_eo, SW_L0CS);
                float64 se1 = v_f32_ld_tnsr_b(a1, S_eo, SW_L0CS), so1 = v_f32_ld_tnsr_b(b1, S_eo, SW_L0CS);
                float64 se2 = v_f32_ld_tnsr_b(a2, S_eo, SW_L0CS), so2 = v_f32_ld_tnsr_b(b2, S_eo, SW_L0CS);
                float64 se3 = v_f32_ld_tnsr_b(a3, S_eo, SW_L0CS), so3 = v_f32_ld_tnsr_b(b3, S_eo, SW_L0CS);
                bfloat128 db0 = v_bf16_ld_tnsr_b(a0, ds, SW_L0CS), db1 = v_bf16_ld_tnsr_b(a1, ds, SW_L0CS);
                bfloat128 db2 = v_bf16_ld_tnsr_b(a2, ds, SW_L0CS), db3 = v_bf16_ld_tnsr_b(a3, ds, SW_L0CS);
                #pragma loop_unroll(1)
                for (; idx + 7 < i1; idx += 4) {
                    const float64_pair_t d0 = v_convert_bf16_to_f32_all_b(db0);
                    const float64_pair_t d1 = v_convert_bf16_to_f32_all_b(db1);
                    const float64_pair_t d2 = v_convert_bf16_to_f32_all_b(db2);
                    const float64_pair_t d3 = v_convert_bf16_to_f32_all_b(db3);
                    const float64_pair_t o0 = {v_f32_mac_b(se0, g0, d0.v1), v_f32_mac_b(so0, g0, d0.v2)};
                    const float64_pair_t o1 = {v_f32_mac_b(se1, g1, d1.v1), v_f32_mac_b(so1, g1, d1.v2)};
                    const float64_pair_t o2 = {v_f32_mac_b(se2, g2, d2.v1), v_f32_mac_b(so2, g2, d2.v2)};
                    const float64_pair_t o3 = {v_f32_mac_b(se3, g3, d3.v1), v_f32_mac_b(so3, g3, d3.v2)};

                    const int nidx = idx + 4;
                    h0 = nidx >> 7; r0 = nidx & 127;
                    h1 = (nidx + 1) >> 7; r1 = (nidx + 1) & 127;
                    h2 = (nidx + 2) >> 7; r2 = (nidx + 2) & 127;
                    h3 = (nidx + 3) >> 7; r3 = (nidx + 3) & 127;
                    g0 = q4gsu_gl_v[h0 - h_lo]; g1 = q4gsu_gl_v[h1 - h_lo];
                    g2 = q4gsu_gl_v[h2 - h_lo]; g3 = q4gsu_gl_v[h3 - h_lo];
                    int5 na0 = {0, r0, h0, 0, 0}, nb0 = {64, r0, h0, 0, 0};
                    int5 na1 = {0, r1, h1, 0, 0}, nb1 = {64, r1, h1, 0, 0};
                    int5 na2 = {0, r2, h2, 0, 0}, nb2 = {64, r2, h2, 0, 0};
                    int5 na3 = {0, r3, h3, 0, 0}, nb3 = {64, r3, h3, 0, 0};
                    se0 = v_f32_ld_tnsr_b(na0, S_eo, SW_L0CS); so0 = v_f32_ld_tnsr_b(nb0, S_eo, SW_L0CS);
                    se1 = v_f32_ld_tnsr_b(na1, S_eo, SW_L0CS); so1 = v_f32_ld_tnsr_b(nb1, S_eo, SW_L0CS);
                    se2 = v_f32_ld_tnsr_b(na2, S_eo, SW_L0CS); so2 = v_f32_ld_tnsr_b(nb2, S_eo, SW_L0CS);
                    se3 = v_f32_ld_tnsr_b(na3, S_eo, SW_L0CS); so3 = v_f32_ld_tnsr_b(nb3, S_eo, SW_L0CS);
                    db0 = v_bf16_ld_tnsr_b(na0, ds, SW_L0CS); db1 = v_bf16_ld_tnsr_b(na1, ds, SW_L0CS);
                    db2 = v_bf16_ld_tnsr_b(na2, ds, SW_L0CS); db3 = v_bf16_ld_tnsr_b(na3, ds, SW_L0CS);

                    v_f32_st_tnsr(a0, S_eo, o0.v1); v_f32_st_tnsr(b0, S_eo, o0.v2);
                    v_f32_st_tnsr(a1, S_eo, o1.v1); v_f32_st_tnsr(b1, S_eo, o1.v2);
                    v_f32_st_tnsr(a2, S_eo, o2.v1); v_f32_st_tnsr(b2, S_eo, o2.v2);
                    v_f32_st_tnsr(a3, S_eo, o3.v1); v_f32_st_tnsr(b3, S_eo, o3.v2);
                    v_bf16_st_tnsr(a0, Sb_out, v_convert_f32_to_bf16_all_b(o0));
                    v_bf16_st_tnsr(a1, Sb_out, v_convert_f32_to_bf16_all_b(o1));
                    v_bf16_st_tnsr(a2, Sb_out, v_convert_f32_to_bf16_all_b(o2));
                    v_bf16_st_tnsr(a3, Sb_out, v_convert_f32_to_bf16_all_b(o3));
                    a0 = na0; b0 = nb0; a1 = na1; b1 = nb1; a2 = na2; b2 = nb2; a3 = na3; b3 = nb3;
                }
                const float64_pair_t d0 = v_convert_bf16_to_f32_all_b(db0);
                const float64_pair_t d1 = v_convert_bf16_to_f32_all_b(db1);
                const float64_pair_t d2 = v_convert_bf16_to_f32_all_b(db2);
                const float64_pair_t d3 = v_convert_bf16_to_f32_all_b(db3);
                const float64_pair_t o0 = {v_f32_mac_b(se0, g0, d0.v1), v_f32_mac_b(so0, g0, d0.v2)};
                const float64_pair_t o1 = {v_f32_mac_b(se1, g1, d1.v1), v_f32_mac_b(so1, g1, d1.v2)};
                const float64_pair_t o2 = {v_f32_mac_b(se2, g2, d2.v1), v_f32_mac_b(so2, g2, d2.v2)};
                const float64_pair_t o3 = {v_f32_mac_b(se3, g3, d3.v1), v_f32_mac_b(so3, g3, d3.v2)};
                v_f32_st_tnsr(a0, S_eo, o0.v1); v_f32_st_tnsr(b0, S_eo, o0.v2);
                v_f32_st_tnsr(a1, S_eo, o1.v1); v_f32_st_tnsr(b1, S_eo, o1.v2);
                v_f32_st_tnsr(a2, S_eo, o2.v1); v_f32_st_tnsr(b2, S_eo, o2.v2);
                v_f32_st_tnsr(a3, S_eo, o3.v1); v_f32_st_tnsr(b3, S_eo, o3.v2);
                v_bf16_st_tnsr(a0, Sb_out, v_convert_f32_to_bf16_all_b(o0));
                v_bf16_st_tnsr(a1, Sb_out, v_convert_f32_to_bf16_all_b(o1));
                v_bf16_st_tnsr(a2, Sb_out, v_convert_f32_to_bf16_all_b(o2));
                v_bf16_st_tnsr(a3, Sb_out, v_convert_f32_to_bf16_all_b(o3));
                idx += 4;
            }
            for (; idx < i1; ++idx) {
                const int h = idx >> 7, r = idx & 127;
                const float64 gv = q4gsu_gl_v[h - h_lo];
                int5 a0 = {0, r, h, 0, 0}, b0 = {64, r, h, 0, 0};
                const float64 se = v_f32_ld_tnsr_b(a0, S_eo, SW_L0CS), so = v_f32_ld_tnsr_b(b0, S_eo, SW_L0CS);
                const float64_pair_t d = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(a0, ds, SW_L0CS));
                const float64_pair_t o = {v_f32_mac_b(se, gv, d.v1), v_f32_mac_b(so, gv, d.v2)};
                v_f32_st_tnsr(a0, S_eo, o.v1); v_f32_st_tnsr(b0, S_eo, o.v2);
                v_bf16_st_tnsr(a0, Sb_out, v_convert_f32_to_bf16_all_b(o));
            }
        }
        return;
    }

    const uint64 l16 = read_lane_id_4b_b() & 15u;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    if (mode == 0) {
        // Exact FP32 Linear [0..63 | 64..127] -> Even/Odd [0,2..126 | 1,3..127] + Linear BF16 Sb_out!
        const uint64 k = l16 & 7u, g1 = (l16 >> 3) & 1u;
        const uint64 src = (k << 1) | g1;
        const uint64 sh_u = (0x80u | (src & 7u) | ((src & 8u) << 2)) * 0x01010101u;
        const uchar256 sh_eo = *((uchar256*)&sh_u);

        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int i0 = tid * per;
            int i1 = i0 + per;
            if (i1 > TOTAL) i1 = TOTAL;
            #pragma loop_unroll(1)
            for (int idx = i0; idx < i1; ++idx) {
                const int h = idx >> 7, r = idx & 127;
                int5 c0 = {0, r, h, 0, 0}, c1 = {64, r, h, 0, 0};
                const float64 a = v_f32_ld_tnsr_b(c0, S_hbm, SW_L0CS);
                const float64 b = v_f32_ld_tnsr_b(c1, S_hbm, SW_L0CS);
                const float64 aeo = v_f32_shuffle_b(a, sh_eo, 0, a);
                const float64 beo = v_f32_shuffle_b(b, sh_eo, 0, b);
                const float64 asw = v_f32_mov_group_b(aeo, 0xffffffff, swap_g, aeo);
                const float64 bsw = v_f32_mov_group_b(beo, 0xffffffff, swap_g, beo);

                float64 se = aeo;
                se = v_f32_mov_dual_group_b(asw, 0xffffffff, 1, 0, MkWr(0, 1), se);
                se = v_f32_mov_dual_group_b(aeo, 0xffffffff, 2, 1, MkWr(1, 0), se);
                se = v_f32_mov_dual_group_b(asw, 0xffffffff, 3, 1, MkWr(0, 1), se);
                se = v_f32_mov_dual_group_b(beo, 0xffffffff, 0, 2, MkWr(1, 0), se);
                se = v_f32_mov_dual_group_b(bsw, 0xffffffff, 1, 2, MkWr(0, 1), se);
                se = v_f32_mov_dual_group_b(beo, 0xffffffff, 2, 3, MkWr(1, 0), se);
                se = v_f32_mov_dual_group_b(bsw, 0xffffffff, 3, 3, MkWr(0, 1), se);

                float64 so = asw;
                so = v_f32_mov_dual_group_b(aeo, 0xffffffff, 1, 0, MkWr(0, 1), so);
                so = v_f32_mov_dual_group_b(asw, 0xffffffff, 2, 1, MkWr(1, 0), so);
                so = v_f32_mov_dual_group_b(aeo, 0xffffffff, 3, 1, MkWr(0, 1), so);
                so = v_f32_mov_dual_group_b(bsw, 0xffffffff, 0, 2, MkWr(1, 0), so);
                so = v_f32_mov_dual_group_b(beo, 0xffffffff, 1, 2, MkWr(0, 1), so);
                so = v_f32_mov_dual_group_b(bsw, 0xffffffff, 2, 3, MkWr(1, 0), so);
                so = v_f32_mov_dual_group_b(beo, 0xffffffff, 3, 3, MkWr(0, 1), so);

                const float64_pair_t eo = {se, so};
                v_f32_st_tnsr(c0, S_eo, se);
                v_f32_st_tnsr(c1, S_eo, so);
                v_bf16_st_tnsr(c0, Sb_out, v_convert_f32_to_bf16_all_b(eo));
            }
        }
        return;
    }

    // mode == 2 (FINI): Exact FP32 Even/Odd S_eo (SRAM) -> Linear S_hbm (HBM)!
    const uint64 k = l16 >> 1, is_odd = l16 & 1u;
    const uint64 sh_iu = (0x80u | k | (is_odd << 5)) * 0x01010101u;
    const uchar256 sh_inv = *((uchar256*)&sh_iu);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int i0 = tid * per;
        int i1 = i0 + per;
        if (i1 > TOTAL) i1 = TOTAL;
        #pragma loop_unroll(1)
        for (int idx = i0; idx < i1; ++idx) {
            const int h = idx >> 7, r = idx & 127;
            int5 c0 = {0, r, h, 0, 0}, c1 = {64, r, h, 0, 0};
            const float64 se = v_f32_ld_tnsr_b(c0, S_eo, SW_L0CS);
            const float64 so = v_f32_ld_tnsr_b(c1, S_eo, SW_L0CS);
            const float64 ses = v_f32_mov_group_b(se, 0xffffffff, swap_g, se);
            const float64 sos = v_f32_mov_group_b(so, 0xffffffff, swap_g, so);

            float64 aeo = se;
            aeo = v_f32_mov_dual_group_b(sos, 0xffffffff, 0, 0, MkWr(0, 1), aeo);
            aeo = v_f32_mov_dual_group_b(ses, 0xffffffff, 0, 1, MkWr(1, 0), aeo);
            aeo = v_f32_mov_dual_group_b(so,  0xffffffff, 0, 1, MkWr(0, 1), aeo);
            aeo = v_f32_mov_dual_group_b(se,  0xffffffff, 1, 2, MkWr(1, 0), aeo);
            aeo = v_f32_mov_dual_group_b(sos, 0xffffffff, 1, 2, MkWr(0, 1), aeo);
            aeo = v_f32_mov_dual_group_b(ses, 0xffffffff, 1, 3, MkWr(1, 0), aeo);
            aeo = v_f32_mov_dual_group_b(so,  0xffffffff, 1, 3, MkWr(0, 1), aeo);

            float64 beo = v_f32_mov_dual_group_b(se, 0xffffffff, 2, 0, MkWr(1, 0), se);
            beo = v_f32_mov_dual_group_b(sos, 0xffffffff, 2, 0, MkWr(0, 1), beo);
            beo = v_f32_mov_dual_group_b(ses, 0xffffffff, 2, 1, MkWr(1, 0), beo);
            beo = v_f32_mov_dual_group_b(so,  0xffffffff, 2, 1, MkWr(0, 1), beo);
            beo = v_f32_mov_dual_group_b(se,  0xffffffff, 3, 2, MkWr(1, 0), beo);
            beo = v_f32_mov_dual_group_b(sos, 0xffffffff, 3, 2, MkWr(0, 1), beo);
            beo = v_f32_mov_dual_group_b(ses, 0xffffffff, 3, 3, MkWr(1, 0), beo);
            beo = v_f32_mov_dual_group_b(so,  0xffffffff, 3, 3, MkWr(0, 1), beo);

            v_f32_st_tnsr(c0, S_hbm, v_f32_shuffle_b(aeo, sh_inv, 0, aeo));
            v_f32_st_tnsr(c1, S_hbm, v_f32_shuffle_b(beo, sh_inv, 0, beo));
        }
    }
}
