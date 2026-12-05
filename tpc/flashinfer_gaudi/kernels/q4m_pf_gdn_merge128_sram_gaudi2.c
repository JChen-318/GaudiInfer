// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Direct Prefill In-SRAM Zero-Concat C=64 -> C=128 4-Pair Schur Merge!
// Merges 4 pairs (8 consecutive C=64 chunks = 512 tokens, HV=32, D=128) directly from HBM + SRAM temps
// (dq_sram, cu_sram, cw_sram) into 4 contiguous 5 MiB C=128 SRAM slots [12..32 MiB) + gl_m[4][32] in ONE 24-TPC launch!
// For each pair k in 0..3 (chunks ca = 2*k, cb = 2*k+1) and head h in 0..31:
//   u_m[h]   = [ u_a,                 u_b - Cu[k]            ]   (out_sram dim3 = 5*k + 0)
//   w_m[h]   = [ w_a,                 ga * w_b - Cw[k]       ]   (out_sram dim3 = 5*k + 1)
//   qd_m[h]  = [ qd_a,                ga * qd_b              ]   (out_sram dim3 = 5*k + 2)
//   kd_m[h]  = [ gb * kd_a,           kd_b                   ]   (out_sram dim3 = 5*k + 3)
//   P_128[h] = [ [p_a, 0],            [D_q[k], p_b]          ]   (out_sram dim3 = 5*k + 4)
//   gl_m[k]  = ga * gb (F32)                                     (gl_m_sram dim1 = k)
//
// Tensors (dim 0 fastest):
//   u_hbm     bf16 [128, 64, 32, 8]
//   w_hbm     bf16 [128, 64, 32, 8]
//   qd_hbm    bf16 [128, 64, 32, 8]
//   kd_hbm    bf16 [128, 64, 32, 8]
//   p_hbm     bf16 [128, 32, 32, 8]   (2 consecutive 64-col rows packed per 256B bfloat128 vector!)
//   gl_hbm    f32  [32, 8]
//   dq_sram   bf16 [128, 32, 32, 4]   (2 consecutive 64-col rows packed per 256B bfloat128 vector!)
//   cu_sram   bf16 [128, 64, 32, 4]
//   cw_sram   bf16 [128, 64, 32, 4]
//   out_sram  bf16 [128, 128, 32, 20]
//   gl_m_sram f32  [32, 4]
// Index space: [24]. Params: none.

#define Q4GM_DG_LO (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1)
#define Q4GM_DG_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float64 q4gm_gl[8];  // 2 KiB VLM: up to 4 pairs x 2 chunks (ZERO s_f32_ld_g -> 0 L0D cache staleness!)

void main(tensor u_hbm, tensor w_hbm, tensor qd_hbm, tensor kd_hbm, tensor p_hbm, tensor gl_hbm,
          tensor dq_sram, tensor cu_sram, tensor cw_sram, tensor out_sram, tensor gl_m_sram)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const bfloat128 vzero = (bfloat128)0;

    // n_pairs (2 for C128-PP, 4 for non-PP) x 32 heads x 16 (4-row tiles)
    const int n_pairs = get_dim_size(gl_m_sram, 1);
    const int TOTAL   = n_pairs << 9;
    const int per     = (TOTAL + 23) / 24;

    // Load all 2*n_pairs F32 decay vectors ONCE via vector SW_L0CS (bypasses L0D scalar cache!)
    for (int k = 0; k < n_pairs; ++k) {
        int5 ga_c = {0, (k << 1),     0, 0, 0};
        int5 gb_c = {0, (k << 1) + 1, 0, 0, 0};
        q4gm_gl[(k << 1)]     = v_f32_ld_tnsr_b(ga_c, gl_hbm, SW_L0CS);
        q4gm_gl[(k << 1) + 1] = v_f32_ld_tnsr_b(gb_c, gl_hbm, SW_L0CS);
    }

    for (int tid = start[0]; tid < end[0]; ++tid) {
        if (tid == 0) {
            // Compute all n_pairs merged F32 decay vectors gl_m[k] = gl[2k] * gl[2k+1] via vector ops (0 scalar stores!)
            for (int k = 0; k < n_pairs; ++k) {
                int5 gm_c = {0, k, 0, 0, 0};
                v_f32_st_tnsr_partial(gm_c, gl_m_sram, q4gm_gl[(k << 1)] * q4gm_gl[(k << 1) + 1], 31, 0);
            }
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > TOTAL) t1 = TOTAL;
        if (t0 >= t1) continue;

        int prev_kh = -1;
        bfloat128 ga_b = vzero, gb_b = vzero;

        #pragma loop_unroll(1)
        for (int tile = t0; tile < t1; ++tile) {
            const int kh = tile >> 4;
            const int k  = kh >> 5;
            const int h  = kh & 31;
            const int r4 = tile & 15;
            const int r  = r4 << 2;
            const int ca = k << 1;
            const int cb = ca + 1;
            const int ob = k * 5;

            if (kh != prev_kh) {
                prev_kh = kh;
                const float64 gfa = v_broadcast_element_f32(q4gm_gl[ca], h);
                const float64 gfb = v_broadcast_element_f32(q4gm_gl[cb], h);
                const float64_pair_t gpa = {gfa, gfa}, gpb = {gfb, gfb};
                ga_b = v_convert_f32_to_bf16_all_b(gpa);
                gb_b = v_convert_f32_to_bf16_all_b(gpb);
            }

            int5 ia0 = {0, r + 0, h, ca, 0}, ia1 = {0, r + 1, h, ca, 0};
            int5 ia2 = {0, r + 2, h, ca, 0}, ia3 = {0, r + 3, h, ca, 0};
            int5 ib0 = {0, r + 0, h, cb, 0}, ib1 = {0, r + 1, h, cb, 0};
            int5 ib2 = {0, r + 2, h, cb, 0}, ib3 = {0, r + 3, h, cb, 0};
            int5 ik0 = {0, r + 0, h, k,  0}, ik1 = {0, r + 1, h, k,  0};
            int5 ik2 = {0, r + 2, h, k,  0}, ik3 = {0, r + 3, h, k,  0};

            // Software-pipelined 5-stage HBM->SRAM merge: next stage's HBM loads issue BEFORE current stage's stores!
            // 1. Load u, issue w loads while storing u_m
            bfloat128 ua0 = v_bf16_ld_tnsr_b(ia0, u_hbm, SW_L0CS), ua1 = v_bf16_ld_tnsr_b(ia1, u_hbm, SW_L0CS);
            bfloat128 ua2 = v_bf16_ld_tnsr_b(ia2, u_hbm, SW_L0CS), ua3 = v_bf16_ld_tnsr_b(ia3, u_hbm, SW_L0CS);
            bfloat128 ub0 = v_bf16_ld_tnsr_b(ib0, u_hbm, SW_L0CS), ub1 = v_bf16_ld_tnsr_b(ib1, u_hbm, SW_L0CS);
            bfloat128 ub2 = v_bf16_ld_tnsr_b(ib2, u_hbm, SW_L0CS), ub3 = v_bf16_ld_tnsr_b(ib3, u_hbm, SW_L0CS);
            bfloat128 cu0 = v_bf16_ld_tnsr_b(ik0, cu_sram, SW_L0CS), cu1 = v_bf16_ld_tnsr_b(ik1, cu_sram, SW_L0CS);
            bfloat128 cu2 = v_bf16_ld_tnsr_b(ik2, cu_sram, SW_L0CS), cu3 = v_bf16_ld_tnsr_b(ik3, cu_sram, SW_L0CS);
            bfloat128 wa0 = v_bf16_ld_tnsr_b(ia0, w_hbm, SW_L0CS), wa1 = v_bf16_ld_tnsr_b(ia1, w_hbm, SW_L0CS);
            bfloat128 wa2 = v_bf16_ld_tnsr_b(ia2, w_hbm, SW_L0CS), wa3 = v_bf16_ld_tnsr_b(ia3, w_hbm, SW_L0CS);
            int5 oa0 = {0, r + 0, h, ob, 0}, oa1 = {0, r + 1, h, ob, 0};
            int5 oa2 = {0, r + 2, h, ob, 0}, oa3 = {0, r + 3, h, ob, 0};
            int5 ob0 = {0, 64 + r + 0, h, ob, 0}, ob1 = {0, 64 + r + 1, h, ob, 0};
            int5 ob2 = {0, 64 + r + 2, h, ob, 0}, ob3 = {0, 64 + r + 3, h, ob, 0};
            v_bf16_st_tnsr(oa0, out_sram, ua0); v_bf16_st_tnsr(oa1, out_sram, ua1);
            v_bf16_st_tnsr(oa2, out_sram, ua2); v_bf16_st_tnsr(oa3, out_sram, ua3);
            v_bf16_st_tnsr(ob0, out_sram, ub0 - cu0); v_bf16_st_tnsr(ob1, out_sram, ub1 - cu1);
            v_bf16_st_tnsr(ob2, out_sram, ub2 - cu2); v_bf16_st_tnsr(ob3, out_sram, ub3 - cu3);

            // 2. Finish w loads, issue qd loads while storing w_m
            bfloat128 wb0 = v_bf16_ld_tnsr_b(ib0, w_hbm, SW_L0CS), wb1 = v_bf16_ld_tnsr_b(ib1, w_hbm, SW_L0CS);
            bfloat128 wb2 = v_bf16_ld_tnsr_b(ib2, w_hbm, SW_L0CS), wb3 = v_bf16_ld_tnsr_b(ib3, w_hbm, SW_L0CS);
            bfloat128 cw0 = v_bf16_ld_tnsr_b(ik0, cw_sram, SW_L0CS), cw1 = v_bf16_ld_tnsr_b(ik1, cw_sram, SW_L0CS);
            bfloat128 cw2 = v_bf16_ld_tnsr_b(ik2, cw_sram, SW_L0CS), cw3 = v_bf16_ld_tnsr_b(ik3, cw_sram, SW_L0CS);
            bfloat128 qa0 = v_bf16_ld_tnsr_b(ia0, qd_hbm, SW_L0CS), qa1 = v_bf16_ld_tnsr_b(ia1, qd_hbm, SW_L0CS);
            bfloat128 qa2 = v_bf16_ld_tnsr_b(ia2, qd_hbm, SW_L0CS), qa3 = v_bf16_ld_tnsr_b(ia3, qd_hbm, SW_L0CS);
            oa0[3] = ob + 1; oa1[3] = ob + 1; oa2[3] = ob + 1; oa3[3] = ob + 1;
            ob0[3] = ob + 1; ob1[3] = ob + 1; ob2[3] = ob + 1; ob3[3] = ob + 1;
            v_bf16_st_tnsr(oa0, out_sram, wa0); v_bf16_st_tnsr(oa1, out_sram, wa1);
            v_bf16_st_tnsr(oa2, out_sram, wa2); v_bf16_st_tnsr(oa3, out_sram, wa3);
            v_bf16_st_tnsr(ob0, out_sram, wb0 * ga_b - cw0); v_bf16_st_tnsr(ob1, out_sram, wb1 * ga_b - cw1);
            v_bf16_st_tnsr(ob2, out_sram, wb2 * ga_b - cw2); v_bf16_st_tnsr(ob3, out_sram, wb3 * ga_b - cw3);

            // 3. Finish qd loads, issue kd loads while storing qd_m
            bfloat128 qb0 = v_bf16_ld_tnsr_b(ib0, qd_hbm, SW_L0CS), qb1 = v_bf16_ld_tnsr_b(ib1, qd_hbm, SW_L0CS);
            bfloat128 qb2 = v_bf16_ld_tnsr_b(ib2, qd_hbm, SW_L0CS), qb3 = v_bf16_ld_tnsr_b(ib3, qd_hbm, SW_L0CS);
            bfloat128 ka0 = v_bf16_ld_tnsr_b(ia0, kd_hbm, SW_L0CS), ka1 = v_bf16_ld_tnsr_b(ia1, kd_hbm, SW_L0CS);
            bfloat128 ka2 = v_bf16_ld_tnsr_b(ia2, kd_hbm, SW_L0CS), ka3 = v_bf16_ld_tnsr_b(ia3, kd_hbm, SW_L0CS);
            oa0[3] = ob + 2; oa1[3] = ob + 2; oa2[3] = ob + 2; oa3[3] = ob + 2;
            ob0[3] = ob + 2; ob1[3] = ob + 2; ob2[3] = ob + 2; ob3[3] = ob + 2;
            v_bf16_st_tnsr(oa0, out_sram, qa0); v_bf16_st_tnsr(oa1, out_sram, qa1);
            v_bf16_st_tnsr(oa2, out_sram, qa2); v_bf16_st_tnsr(oa3, out_sram, qa3);
            v_bf16_st_tnsr(ob0, out_sram, qb0 * ga_b); v_bf16_st_tnsr(ob1, out_sram, qb1 * ga_b);
            v_bf16_st_tnsr(ob2, out_sram, qb2 * ga_b); v_bf16_st_tnsr(ob3, out_sram, qb3 * ga_b);

            // 4. Finish kd loads, issue p_hbm + dq_sram loads while storing kd_m
            bfloat128 kb0 = v_bf16_ld_tnsr_b(ib0, kd_hbm, SW_L0CS), kb1 = v_bf16_ld_tnsr_b(ib1, kd_hbm, SW_L0CS);
            bfloat128 kb2 = v_bf16_ld_tnsr_b(ib2, kd_hbm, SW_L0CS), kb3 = v_bf16_ld_tnsr_b(ib3, kd_hbm, SW_L0CS);
            const int rp = r4 << 1;
            int5 pa0c = {0, rp,     h, ca, 0}, pa1c = {0, rp + 1, h, ca, 0};
            int5 pb0c = {0, rp,     h, cb, 0}, pb1c = {0, rp + 1, h, cb, 0};
            int5 dq0c = {0, rp,     h, k,  0}, dq1c = {0, rp + 1, h, k,  0};
            const bfloat128 pa0 = v_bf16_ld_tnsr_b(pa0c, p_hbm, SW_L0CS);
            const bfloat128 pa1 = v_bf16_ld_tnsr_b(pa1c, p_hbm, SW_L0CS);
            const bfloat128 pb0 = v_bf16_ld_tnsr_b(pb0c, p_hbm, SW_L0CS);
            const bfloat128 pb1 = v_bf16_ld_tnsr_b(pb1c, p_hbm, SW_L0CS);
            const bfloat128 dq0 = v_bf16_ld_tnsr_b(dq0c, dq_sram, SW_L0CS);
            const bfloat128 dq1 = v_bf16_ld_tnsr_b(dq1c, dq_sram, SW_L0CS);
            oa0[3] = ob + 3; oa1[3] = ob + 3; oa2[3] = ob + 3; oa3[3] = ob + 3;
            ob0[3] = ob + 3; ob1[3] = ob + 3; ob2[3] = ob + 3; ob3[3] = ob + 3;
            v_bf16_st_tnsr(oa0, out_sram, ka0 * gb_b); v_bf16_st_tnsr(oa1, out_sram, ka1 * gb_b);
            v_bf16_st_tnsr(oa2, out_sram, ka2 * gb_b); v_bf16_st_tnsr(oa3, out_sram, ka3 * gb_b);
            v_bf16_st_tnsr(ob0, out_sram, kb0); v_bf16_st_tnsr(ob1, out_sram, kb1);
            v_bf16_st_tnsr(ob2, out_sram, kb2); v_bf16_st_tnsr(ob3, out_sram, kb3);

            // 5. P_128 = [[p_a, 0], [D_q, p_b]]
            const bfloat128 t0r = v_bf16_mov_dual_group_all_b(pa0, 0xffffffff, 0, 1, 0, 0, Q4GM_DG_LO, vzero);
            const bfloat128 t1r = v_bf16_mov_dual_group_all_b(pa0, 0xffffffff, 2, 3, 0, 0, Q4GM_DG_LO, vzero);
            const bfloat128 t2r = v_bf16_mov_dual_group_all_b(pa1, 0xffffffff, 0, 1, 0, 0, Q4GM_DG_LO, vzero);
            const bfloat128 t3r = v_bf16_mov_dual_group_all_b(pa1, 0xffffffff, 2, 3, 0, 0, Q4GM_DG_LO, vzero);
            const bfloat128 b0r = v_bf16_mov_dual_group_all_b(pb0, 0xffffffff, 0, 0, 0, 1, Q4GM_DG_HI, dq0);
            const bfloat128 b1r = v_bf16_mov_dual_group_all_b(dq0, 0xffffffff, 2, 3, 0, 0, Q4GM_DG_LO, pb0);
            const bfloat128 b2r = v_bf16_mov_dual_group_all_b(pb1, 0xffffffff, 0, 0, 0, 1, Q4GM_DG_HI, dq1);
            const bfloat128 b3r = v_bf16_mov_dual_group_all_b(dq1, 0xffffffff, 2, 3, 0, 0, Q4GM_DG_LO, pb1);
            oa0[3] = ob + 4; oa1[3] = ob + 4; oa2[3] = ob + 4; oa3[3] = ob + 4;
            ob0[3] = ob + 4; ob1[3] = ob + 4; ob2[3] = ob + 4; ob3[3] = ob + 4;
            v_bf16_st_tnsr(oa0, out_sram, t0r); v_bf16_st_tnsr(oa1, out_sram, t1r);
            v_bf16_st_tnsr(oa2, out_sram, t2r); v_bf16_st_tnsr(oa3, out_sram, t3r);
            v_bf16_st_tnsr(ob0, out_sram, b0r); v_bf16_st_tnsr(ob1, out_sram, b1r);
            v_bf16_st_tnsr(ob2, out_sram, b2r); v_bf16_st_tnsr(ob3, out_sram, b3r);
        }
    }
}
