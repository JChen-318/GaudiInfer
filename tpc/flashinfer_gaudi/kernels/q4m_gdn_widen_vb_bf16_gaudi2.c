// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe GDN Prefill Fused Widen+Scale: computes {kw, qd, kd, vb} in ONE pass (reads kc ONCE instead of twice!).
// ZERO scalar HBM loads: vector-loads all 8x64 scale vectors ONCE per bk into 4 KiB VLM, 2-row SWP (8 loads = 2 KiB/TPC in-flight)!
// Tensors (dim 0 fastest):
//   qc   bf16 [128, 64, BK]
//   kc   bf16 [128, 64, BK]
//   vc   bf16 [128, 64, BV]
//   ws2  bf16 [64, BV]
//   gm2  bf16 [64, BV]
//   tl2  bf16 [64, BV]
//   bt2  bf16 [64, BV]
//   kw   bf16 [128, 64, BV]
//   qd   bf16 [128, 64, BV]
//   kd   bf16 [128, 64, BV]
//   vb   bf16 [128, 64, BV]
// Index space: [BK]. Params: none.

__local__ float64 q4wv_sc[16];  // 4 KiB VLM: 8 scale vectors x {even, odd}

static inline bfloat128 q4wv_bcast(float64 fv, int p) {
    const float64 f = v_broadcast_element_f32(fv, p);
    const float64_pair_t pr = {f, f};
    return v_convert_f32_to_bf16_all_b(pr);
}
#define Q4WV_BCAST(FV, P) q4wv_bcast((FV), (P))

void main(tensor qc, tensor kc, tensor vc, tensor ws2, tensor gm2, tensor tl2, tensor bt2,
          tensor kw, tensor qd, tensor kd, tensor vb)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int BK     = get_dim_size(kc, 2);
    const int BV     = get_dim_size(vc, 2);
    const int REP    = BV / BK;

    if (REP == 2) {
        #pragma loop_unroll(1)
        for (int bk = start[0]; bk < end[0]; ++bk) {
            const int bva = bk << 1;
            const int bvb = bva + 1;
            int5 sa = {0, bva, 0, 0, 0}, sb = {0, bvb, 0, 0, 0};
            // Load ALL 8 x 64 scale elements in 8 vector loads (replaces 512 serial scalar HBM loads!)
            const float64_pair_t p_wsa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sa, ws2, SW_L0CS));
            const float64_pair_t p_gma = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sa, gm2, SW_L0CS));
            const float64_pair_t p_tla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sa, tl2, SW_L0CS));
            const float64_pair_t p_bta = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sa, bt2, SW_L0CS));
            const float64_pair_t p_wsb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sb, ws2, SW_L0CS));
            const float64_pair_t p_gmb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sb, gm2, SW_L0CS));
            const float64_pair_t p_tlb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sb, tl2, SW_L0CS));
            const float64_pair_t p_btb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sb, bt2, SW_L0CS));
            q4wv_sc[0]  = p_wsa.v1; q4wv_sc[1]  = p_wsa.v2;
            q4wv_sc[2]  = p_gma.v1; q4wv_sc[3]  = p_gma.v2;
            q4wv_sc[4]  = p_tla.v1; q4wv_sc[5]  = p_tla.v2;
            q4wv_sc[6]  = p_bta.v1; q4wv_sc[7]  = p_bta.v2;
            q4wv_sc[8]  = p_wsb.v1; q4wv_sc[9]  = p_wsb.v2;
            q4wv_sc[10] = p_gmb.v1; q4wv_sc[11] = p_gmb.v2;
            q4wv_sc[12] = p_tlb.v1; q4wv_sc[13] = p_tlb.v2;
            q4wv_sc[14] = p_btb.v1; q4wv_sc[15] = p_btb.v2;

            // 2-row software-pipelined loop (8x 256B = 2 KiB/TPC in-flight!)
            int5 rk0 = {0, 0, bk, 0, 0}, ra0 = {0, 0, bva, 0, 0}, rb0 = {0, 0, bvb, 0, 0};
            int5 rk1 = {0, 1, bk, 0, 0}, ra1 = {0, 1, bva, 0, 0}, rb1 = {0, 1, bvb, 0, 0};
            bfloat128 k0 = v_bf16_ld_tnsr_b(rk0, kc, SW_L0CS), q0 = v_bf16_ld_tnsr_b(rk0, qc, SW_L0CS);
            bfloat128 va0 = v_bf16_ld_tnsr_b(ra0, vc, SW_L0CS), vb0 = v_bf16_ld_tnsr_b(rb0, vc, SW_L0CS);
            bfloat128 k1 = v_bf16_ld_tnsr_b(rk1, kc, SW_L0CS), q1 = v_bf16_ld_tnsr_b(rk1, qc, SW_L0CS);
            bfloat128 va1 = v_bf16_ld_tnsr_b(ra1, vc, SW_L0CS), vb1 = v_bf16_ld_tnsr_b(rb1, vc, SW_L0CS);

            #pragma loop_unroll(1)
            for (int p = 0; p < 31; ++p) {
                const int r = p << 1;
                const bfloat128 wsa0 = Q4WV_BCAST(q4wv_sc[0], p),  wsb0 = Q4WV_BCAST(q4wv_sc[8], p);
                const bfloat128 gma0 = Q4WV_BCAST(q4wv_sc[2], p),  gmb0 = Q4WV_BCAST(q4wv_sc[10], p);
                const bfloat128 tla0 = Q4WV_BCAST(q4wv_sc[4], p),  tlb0 = Q4WV_BCAST(q4wv_sc[12], p);
                const bfloat128 bta0 = Q4WV_BCAST(q4wv_sc[6], p),  btb0 = Q4WV_BCAST(q4wv_sc[14], p);
                int5 oa = {0, r, bva, 0, 0}, ob = {0, r, bvb, 0, 0};
                v_bf16_st_tnsr(oa, kw, k0  * wsa0); v_bf16_st_tnsr(ob, kw, k0  * wsb0);
                v_bf16_st_tnsr(oa, qd, q0  * gma0); v_bf16_st_tnsr(ob, qd, q0  * gmb0);
                v_bf16_st_tnsr(oa, kd, k0  * tla0); v_bf16_st_tnsr(ob, kd, k0  * tlb0);
                v_bf16_st_tnsr(oa, vb, va0 * bta0); v_bf16_st_tnsr(ob, vb, vb0 * btb0);

                rk0[1] = r + 2; ra0[1] = r + 2; rb0[1] = r + 2;
                k0 = v_bf16_ld_tnsr_b(rk0, kc, SW_L0CS); q0 = v_bf16_ld_tnsr_b(rk0, qc, SW_L0CS);
                va0 = v_bf16_ld_tnsr_b(ra0, vc, SW_L0CS); vb0 = v_bf16_ld_tnsr_b(rb0, vc, SW_L0CS);

                const bfloat128 wsa1 = Q4WV_BCAST(q4wv_sc[1], p),  wsb1 = Q4WV_BCAST(q4wv_sc[9], p);
                const bfloat128 gma1 = Q4WV_BCAST(q4wv_sc[3], p),  gmb1 = Q4WV_BCAST(q4wv_sc[11], p);
                const bfloat128 tla1 = Q4WV_BCAST(q4wv_sc[5], p),  tlb1 = Q4WV_BCAST(q4wv_sc[13], p);
                const bfloat128 bta1 = Q4WV_BCAST(q4wv_sc[7], p),  btb1 = Q4WV_BCAST(q4wv_sc[15], p);
                oa[1] = r + 1; ob[1] = r + 1;
                v_bf16_st_tnsr(oa, kw, k1  * wsa1); v_bf16_st_tnsr(ob, kw, k1  * wsb1);
                v_bf16_st_tnsr(oa, qd, q1  * gma1); v_bf16_st_tnsr(ob, qd, q1  * gmb1);
                v_bf16_st_tnsr(oa, kd, k1  * tla1); v_bf16_st_tnsr(ob, kd, k1  * tlb1);
                v_bf16_st_tnsr(oa, vb, va1 * bta1); v_bf16_st_tnsr(ob, vb, vb1 * btb1);

                rk1[1] = r + 3; ra1[1] = r + 3; rb1[1] = r + 3;
                k1 = v_bf16_ld_tnsr_b(rk1, kc, SW_L0CS); q1 = v_bf16_ld_tnsr_b(rk1, qc, SW_L0CS);
                va1 = v_bf16_ld_tnsr_b(ra1, vc, SW_L0CS); vb1 = v_bf16_ld_tnsr_b(rb1, vc, SW_L0CS);
            }
            {
                const int p = 31;
                int5 oa = {0, 62, bva, 0, 0}, ob = {0, 62, bvb, 0, 0};
                v_bf16_st_tnsr(oa, kw, k0  * Q4WV_BCAST(q4wv_sc[0], p));  v_bf16_st_tnsr(ob, kw, k0  * Q4WV_BCAST(q4wv_sc[8], p));
                v_bf16_st_tnsr(oa, qd, q0  * Q4WV_BCAST(q4wv_sc[2], p));  v_bf16_st_tnsr(ob, qd, q0  * Q4WV_BCAST(q4wv_sc[10], p));
                v_bf16_st_tnsr(oa, kd, k0  * Q4WV_BCAST(q4wv_sc[4], p));  v_bf16_st_tnsr(ob, kd, k0  * Q4WV_BCAST(q4wv_sc[12], p));
                v_bf16_st_tnsr(oa, vb, va0 * Q4WV_BCAST(q4wv_sc[6], p));  v_bf16_st_tnsr(ob, vb, vb0 * Q4WV_BCAST(q4wv_sc[14], p));
                oa[1] = 63; ob[1] = 63;
                v_bf16_st_tnsr(oa, kw, k1  * Q4WV_BCAST(q4wv_sc[1], p));  v_bf16_st_tnsr(ob, kw, k1  * Q4WV_BCAST(q4wv_sc[9], p));
                v_bf16_st_tnsr(oa, qd, q1  * Q4WV_BCAST(q4wv_sc[3], p));  v_bf16_st_tnsr(ob, qd, q1  * Q4WV_BCAST(q4wv_sc[11], p));
                v_bf16_st_tnsr(oa, kd, k1  * Q4WV_BCAST(q4wv_sc[5], p));  v_bf16_st_tnsr(ob, kd, k1  * Q4WV_BCAST(q4wv_sc[13], p));
                v_bf16_st_tnsr(oa, vb, va1 * Q4WV_BCAST(q4wv_sc[7], p));  v_bf16_st_tnsr(ob, vb, vb1 * Q4WV_BCAST(q4wv_sc[15], p));
            }
        }
        return;
    }

    #pragma loop_unroll(1)
    for (int bk = start[0]; bk < end[0]; ++bk) {
        const int bv0 = bk * REP;
        #pragma loop_unroll(1)
        for (int rep = 0; rep < REP; ++rep) {
            const int bv = bv0 + rep;
            int5 sc = {0, bv, 0, 0, 0};
            const float64_pair_t p_ws = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, ws2, SW_L0CS));
            const float64_pair_t p_gm = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, gm2, SW_L0CS));
            const float64_pair_t p_tl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, tl2, SW_L0CS));
            const float64_pair_t p_bt = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, bt2, SW_L0CS));
            q4wv_sc[0] = p_ws.v1; q4wv_sc[1] = p_ws.v2;
            q4wv_sc[2] = p_gm.v1; q4wv_sc[3] = p_gm.v2;
            q4wv_sc[4] = p_tl.v1; q4wv_sc[5] = p_tl.v2;
            q4wv_sc[6] = p_bt.v1; q4wv_sc[7] = p_bt.v2;
            #pragma loop_unroll(1)
            for (int p = 0; p < 32; ++p) {
                const int r = p << 1;
                int5 rk0 = {0, r,     bk, 0, 0}, rv0 = {0, r,     bv, 0, 0};
                int5 rk1 = {0, r + 1, bk, 0, 0}, rv1 = {0, r + 1, bv, 0, 0};
                const bfloat128 k0 = v_bf16_ld_tnsr_b(rk0, kc, SW_L0CS), q0 = v_bf16_ld_tnsr_b(rk0, qc, SW_L0CS), v0 = v_bf16_ld_tnsr_b(rv0, vc, SW_L0CS);
                const bfloat128 k1 = v_bf16_ld_tnsr_b(rk1, kc, SW_L0CS), q1 = v_bf16_ld_tnsr_b(rk1, qc, SW_L0CS), v1 = v_bf16_ld_tnsr_b(rv1, vc, SW_L0CS);
                v_bf16_st_tnsr(rv0, kw, k0 * Q4WV_BCAST(q4wv_sc[0], p));
                v_bf16_st_tnsr(rv0, qd, q0 * Q4WV_BCAST(q4wv_sc[2], p));
                v_bf16_st_tnsr(rv0, kd, k0 * Q4WV_BCAST(q4wv_sc[4], p));
                v_bf16_st_tnsr(rv0, vb, v0 * Q4WV_BCAST(q4wv_sc[6], p));
                v_bf16_st_tnsr(rv1, kw, k1 * Q4WV_BCAST(q4wv_sc[1], p));
                v_bf16_st_tnsr(rv1, qd, q1 * Q4WV_BCAST(q4wv_sc[3], p));
                v_bf16_st_tnsr(rv1, kd, k1 * Q4WV_BCAST(q4wv_sc[5], p));
                v_bf16_st_tnsr(rv1, vb, v1 * Q4WV_BCAST(q4wv_sc[7], p));
            }
        }
    }
}
