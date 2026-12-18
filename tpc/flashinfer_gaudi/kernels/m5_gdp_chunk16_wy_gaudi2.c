// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Chunk-16 Exact WY Triangular Inversion + Intra-Chunk Causal Attention Matrix (LUT-free).
// Zero-NOP 4-way interleaved ink_exp + P_intra, cross-row G_kk prefetch, and constant-mask 16-lane
// dual-group shuffles (eliminating all runtime v_broadcast_element_f32 chains and scalar tail loops!).
// Tensors (dim 0 fastest):
//   G_kk    f32  [64, 64, B]
//   G_qk    f32  [64, 16, B]
//   g_step  f32  [64, B]
//   beta    f32  [64, B]
//   M_inv   bf16 [64, 64, B]
//   P_intra bf16 [64, 16, B]
// Index space: [B] where B = NC * 24. Params: none.
#include "m5_math_gaudi2.h"

__local__ float64 m5_wy_M[48];
__local__ float64 m5_wy_exp[16];

// 4-way zero-stall interleaved LUT-free ink_exp (F32, 64 lanes)
#define M5_WY_EXP4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
        const float64 _xc0 = v_f32_min_b(v_f32_max_b((X0), -87.0f), 88.0f); \
        const float64 _xc1 = v_f32_min_b(v_f32_max_b((X1), -87.0f), 88.0f); \
        const float64 _xc2 = v_f32_min_b(v_f32_max_b((X2), -87.0f), 88.0f); \
        const float64 _xc3 = v_f32_min_b(v_f32_max_b((X3), -87.0f), 88.0f); \
        const float64 _t0 = _xc0 * 1.4426950408889634f; \
        const float64 _t1 = _xc1 * 1.4426950408889634f; \
        const float64 _t2 = _xc2 * 1.4426950408889634f; \
        const float64 _t3 = _xc3 * 1.4426950408889634f; \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE); \
        const int64 _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0); \
        const float64 _f3 = _t3 - v_convert_i32_to_f32_b(_n3, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f, _p2 = 0.0013333558f, _p3 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.0096181291f); _p3 = v_f32_mac_b(_p3, _f3, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        _p2 = v_f32_mac_b(_p2, _f2, 1.0f);          _p3 = v_f32_mac_b(_p3, _f3, 1.0f); \
        (O0) = _p0 * as_float64((_n0 + 127) << 23); \
        (O1) = _p1 * as_float64((_n1 + 127) << 23); \
        (O2) = _p2 * as_float64((_n2 + 127) << 23); \
        (O3) = _p3 * as_float64((_n3 + 127) << 23); \
    } while (0)

// 4-way zero-stall interleaved F32->BF16 lower-64 pack + partial store
#define M5_WY_ST4_LO64(TNS, BH, R0, F0, F1, F2, F3) do { \
        const bfloat128 _sp0 = v_convert_f32_to_bf16_b((F0), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 _sp1 = v_convert_f32_to_bf16_b((F1), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 _sp2 = v_convert_f32_to_bf16_b((F2), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 _sp3 = v_convert_f32_to_bf16_b((F3), 0, SW_RHNE, (bfloat128)0); \
        bfloat128 _pk0 = v_bf16_pack_b(_sp0, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 _pk1 = v_bf16_pack_b(_sp1, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 _pk2 = v_bf16_pack_b(_sp2, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 _pk3 = v_bf16_pack_b(_sp3, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        _pk0 = v_bf16_pack_b(_sp0, SW_GROUP_1 | SW_STRIDE_2, _pk0); \
        _pk1 = v_bf16_pack_b(_sp1, SW_GROUP_1 | SW_STRIDE_2, _pk1); \
        _pk2 = v_bf16_pack_b(_sp2, SW_GROUP_1 | SW_STRIDE_2, _pk2); \
        _pk3 = v_bf16_pack_b(_sp3, SW_GROUP_1 | SW_STRIDE_2, _pk3); \
        const bfloat128 _o0 = v_bf16_mov_dual_group_pack_b(_pk0, SW_PACK21, (bfloat128)0); \
        const bfloat128 _o1 = v_bf16_mov_dual_group_pack_b(_pk1, SW_PACK21, (bfloat128)0); \
        const bfloat128 _o2 = v_bf16_mov_dual_group_pack_b(_pk2, SW_PACK21, (bfloat128)0); \
        const bfloat128 _o3 = v_bf16_mov_dual_group_pack_b(_pk3, SW_PACK21, (bfloat128)0); \
        int5 _c0 = {0, (R0) + 0, (BH), 0, 0}; \
        int5 _c1 = {0, (R0) + 1, (BH), 0, 0}; \
        int5 _c2 = {0, (R0) + 2, (BH), 0, 0}; \
        int5 _c3 = {0, (R0) + 3, (BH), 0, 0}; \
        v_bf16_st_tnsr_partial(_c0, (TNS), _o0, 63, 0); \
        v_bf16_st_tnsr_partial(_c1, (TNS), _o1, 63, 0); \
        v_bf16_st_tnsr_partial(_c2, (TNS), _o2, 63, 0); \
        v_bf16_st_tnsr_partial(_c3, (TNS), _o3, 63, 0); \
    } while (0)

// Constant-mask 4-element forward-substitution accumulation (8 cycles total, 0 dynamic broadcasts!)
#define M5_WY_ACC4(DGV, JBASE, MK0, MK1, MK2, MK3) do { \
        const float64 _a0 = v_f32_shuffle_b((DGV), (uchar256)(unsigned char)(MK0), 0, (DGV)); \
        const float64 _a1 = v_f32_shuffle_b((DGV), (uchar256)(unsigned char)(MK1), 0, (DGV)); \
        const float64 _a2 = v_f32_shuffle_b((DGV), (uchar256)(unsigned char)(MK2), 0, (DGV)); \
        const float64 _a3 = v_f32_shuffle_b((DGV), (uchar256)(unsigned char)(MK3), 0, (DGV)); \
        m0 = v_f32_mac_b(m5_wy_M[(JBASE) + 0], _a0, m0); \
        m1 = v_f32_mac_b(m5_wy_M[(JBASE) + 1], _a1, m1); \
        m2 = v_f32_mac_b(m5_wy_M[(JBASE) + 2], _a2, m2); \
        m3 = v_f32_mac_b(m5_wy_M[(JBASE) + 3], _a3, m3); \
    } while (0)

// Broadcast lane K (0..15) of a dual-group-replicated vector using 1 single shuffle instruction
#define M5_WY_BCAST16(DGV, K) \
    v_f32_shuffle_b((DGV), (uchar256)(unsigned char)(0x80 | (((K) & 8) << 2) | ((K) & 7)), 0, (DGV))

void main(tensor G_kk, tensor G_qk, tensor g_step, tensor beta, tensor M_inv, tensor P_intra)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 ilanes = (int64)read_lane_id_4b_b();
    const bfloat128 zb = (bfloat128)0;

    // Guarantee m5_wy_M[0..47] is finite on the very first chunk so 0.0f * m5_wy_M[j] == 0.0f for j >= i
    for (int i = 0; i < 48; ++i) m5_wy_M[i] = 0.0f;

    for (int bh = start[0]; bh < end[0]; ++bh) {
        int5 vc = {0, bh, 0, 0, 0};
        const float64 gv = v_f32_ld_tnsr_b(vc, g_step, SW_L0CS);
        const float64 bv = v_f32_ld_tnsr_b(vc, beta, SW_L0CS);

        const float64 gv0 = v_f32_mov_dual_group_all_b(gv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const float64 gv1 = v_f32_mov_dual_group_all_b(gv, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 gv2 = v_f32_mov_dual_group_all_b(gv, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);

        // Phase 1: Compute all 16 exp_t[0..15] + P_intra[0..15] in 4 groups of 4 tokens (4-way zero-stall!)
        // Group 0: lt = 0, 1, 2, 3 (lim-1 = 2, 5, 8, 11 -> all in gv0)
        {
            int5 qc0 = {0, 0, bh, 0, 0}, qc1 = {0, 1, bh, 0, 0}, qc2 = {0, 2, bh, 0, 0}, qc3 = {0, 3, bh, 0, 0};
            const float64 qk0 = v_f32_ld_tnsr_b(qc0, G_qk, SW_L0CS);
            const float64 qk1 = v_f32_ld_tnsr_b(qc1, G_qk, SW_L0CS);
            const float64 qk2 = v_f32_ld_tnsr_b(qc2, G_qk, SW_L0CS);
            const float64 qk3 = v_f32_ld_tnsr_b(qc3, G_qk, SW_L0CS);
            const float64 gd0 = v_f32_sel_less_i32_b(ilanes,  3, M5_WY_BCAST16(gv0,  2) - gv, -87.0f);
            const float64 gd1 = v_f32_sel_less_i32_b(ilanes,  6, M5_WY_BCAST16(gv0,  5) - gv, -87.0f);
            const float64 gd2 = v_f32_sel_less_i32_b(ilanes,  9, M5_WY_BCAST16(gv0,  8) - gv, -87.0f);
            const float64 gd3 = v_f32_sel_less_i32_b(ilanes, 12, M5_WY_BCAST16(gv0, 11) - gv, -87.0f);
            float64 e0, e1, e2, e3;
            M5_WY_EXP4(gd0, gd1, gd2, gd3, e0, e1, e2, e3);
            m5_wy_exp[0] = e0; m5_wy_exp[1] = e1; m5_wy_exp[2] = e2; m5_wy_exp[3] = e3;
            M5_WY_ST4_LO64(P_intra, bh, 0,
                v_f32_sel_less_i32_b(ilanes,  3, e0 * qk0, 0.0f),
                v_f32_sel_less_i32_b(ilanes,  6, e1 * qk1, 0.0f),
                v_f32_sel_less_i32_b(ilanes,  9, e2 * qk2, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 12, e3 * qk3, 0.0f));
        }
        // Group 1: lt = 4, 5, 6, 7 (lim-1 = 14[dg0], 17[dg1:1], 20[dg1:4], 23[dg1:7])
        {
            int5 qc0 = {0, 4, bh, 0, 0}, qc1 = {0, 5, bh, 0, 0}, qc2 = {0, 6, bh, 0, 0}, qc3 = {0, 7, bh, 0, 0};
            const float64 qk0 = v_f32_ld_tnsr_b(qc0, G_qk, SW_L0CS);
            const float64 qk1 = v_f32_ld_tnsr_b(qc1, G_qk, SW_L0CS);
            const float64 qk2 = v_f32_ld_tnsr_b(qc2, G_qk, SW_L0CS);
            const float64 qk3 = v_f32_ld_tnsr_b(qc3, G_qk, SW_L0CS);
            const float64 gd0 = v_f32_sel_less_i32_b(ilanes, 15, M5_WY_BCAST16(gv0, 14) - gv, -87.0f);
            const float64 gd1 = v_f32_sel_less_i32_b(ilanes, 18, M5_WY_BCAST16(gv1,  1) - gv, -87.0f);
            const float64 gd2 = v_f32_sel_less_i32_b(ilanes, 21, M5_WY_BCAST16(gv1,  4) - gv, -87.0f);
            const float64 gd3 = v_f32_sel_less_i32_b(ilanes, 24, M5_WY_BCAST16(gv1,  7) - gv, -87.0f);
            float64 e0, e1, e2, e3;
            M5_WY_EXP4(gd0, gd1, gd2, gd3, e0, e1, e2, e3);
            m5_wy_exp[4] = e0; m5_wy_exp[5] = e1; m5_wy_exp[6] = e2; m5_wy_exp[7] = e3;
            M5_WY_ST4_LO64(P_intra, bh, 4,
                v_f32_sel_less_i32_b(ilanes, 15, e0 * qk0, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 18, e1 * qk1, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 21, e2 * qk2, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 24, e3 * qk3, 0.0f));
        }
        // Group 2: lt = 8, 9, 10, 11 (lim-1 = 26[dg1:10], 29[dg1:13], 32[dg2:0], 35[dg2:3])
        {
            int5 qc0 = {0, 8, bh, 0, 0}, qc1 = {0, 9, bh, 0, 0}, qc2 = {0, 10, bh, 0, 0}, qc3 = {0, 11, bh, 0, 0};
            const float64 qk0 = v_f32_ld_tnsr_b(qc0, G_qk, SW_L0CS);
            const float64 qk1 = v_f32_ld_tnsr_b(qc1, G_qk, SW_L0CS);
            const float64 qk2 = v_f32_ld_tnsr_b(qc2, G_qk, SW_L0CS);
            const float64 qk3 = v_f32_ld_tnsr_b(qc3, G_qk, SW_L0CS);
            const float64 gd0 = v_f32_sel_less_i32_b(ilanes, 27, M5_WY_BCAST16(gv1, 10) - gv, -87.0f);
            const float64 gd1 = v_f32_sel_less_i32_b(ilanes, 30, M5_WY_BCAST16(gv1, 13) - gv, -87.0f);
            const float64 gd2 = v_f32_sel_less_i32_b(ilanes, 33, M5_WY_BCAST16(gv2,  0) - gv, -87.0f);
            const float64 gd3 = v_f32_sel_less_i32_b(ilanes, 36, M5_WY_BCAST16(gv2,  3) - gv, -87.0f);
            float64 e0, e1, e2, e3;
            M5_WY_EXP4(gd0, gd1, gd2, gd3, e0, e1, e2, e3);
            m5_wy_exp[8] = e0; m5_wy_exp[9] = e1; m5_wy_exp[10] = e2; m5_wy_exp[11] = e3;
            M5_WY_ST4_LO64(P_intra, bh, 8,
                v_f32_sel_less_i32_b(ilanes, 27, e0 * qk0, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 30, e1 * qk1, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 33, e2 * qk2, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 36, e3 * qk3, 0.0f));
        }
        // Group 3: lt = 12, 13, 14, 15 (lim-1 = 38[dg2:6], 41[dg2:9], 44[dg2:12], 47[dg2:15])
        {
            int5 qc0 = {0, 12, bh, 0, 0}, qc1 = {0, 13, bh, 0, 0}, qc2 = {0, 14, bh, 0, 0}, qc3 = {0, 15, bh, 0, 0};
            const float64 qk0 = v_f32_ld_tnsr_b(qc0, G_qk, SW_L0CS);
            const float64 qk1 = v_f32_ld_tnsr_b(qc1, G_qk, SW_L0CS);
            const float64 qk2 = v_f32_ld_tnsr_b(qc2, G_qk, SW_L0CS);
            const float64 qk3 = v_f32_ld_tnsr_b(qc3, G_qk, SW_L0CS);
            const float64 gd0 = v_f32_sel_less_i32_b(ilanes, 39, M5_WY_BCAST16(gv2,  6) - gv, -87.0f);
            const float64 gd1 = v_f32_sel_less_i32_b(ilanes, 42, M5_WY_BCAST16(gv2,  9) - gv, -87.0f);
            const float64 gd2 = v_f32_sel_less_i32_b(ilanes, 45, M5_WY_BCAST16(gv2, 12) - gv, -87.0f);
            const float64 gd3 = v_f32_sel_less_i32_b(ilanes, 48, M5_WY_BCAST16(gv2, 15) - gv, -87.0f);
            float64 e0, e1, e2, e3;
            M5_WY_EXP4(gd0, gd1, gd2, gd3, e0, e1, e2, e3);
            m5_wy_exp[12] = e0; m5_wy_exp[13] = e1; m5_wy_exp[14] = e2; m5_wy_exp[15] = e3;
            M5_WY_ST4_LO64(P_intra, bh, 12,
                v_f32_sel_less_i32_b(ilanes, 39, e0 * qk0, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 42, e1 * qk1, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 45, e2 * qk2, 0.0f),
                v_f32_sel_less_i32_b(ilanes, 48, e3 * qk3, 0.0f));
        }

        // Phase 2: Forward substitution M_inv[0..47] with cross-row G_kk prefetch & constant-mask shuffles
        const float64 bv0 = v_f32_mov_dual_group_all_b(bv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const float64 bv1 = v_f32_mov_dual_group_all_b(bv, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 bv2 = v_f32_mov_dual_group_all_b(bv, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);

        // Row 0 is trivially e_0; prefetch G_kk[1] while storing m5_wy_M[0]
        m5_wy_M[0] = v_f32_sel_eq_i32_b(ilanes, 0, 1.0f, 0.0f);
        int5 gc = {0, 1, bh, 0, 0};
        float64 kk_row = v_f32_ld_tnsr_b(gc, G_kk, SW_L0CS);
        int lt = 0;
        int m_cnt = 1;

        #pragma loop_unroll(1)
        for (int i = 1; i < 48; ++i) {
            const int ni = (i + 1 < 48) ? (i + 1) : 47;
            gc[1] = ni;
            const float64 kk_next = v_f32_ld_tnsr_b(gc, G_kk, SW_L0CS);

            const float64 exp_t = m5_wy_exp[lt];
            const float64 bdg = (i < 16) ? bv0 : ((i < 32) ? bv1 : bv2);
            const uchar256 bmk = (uchar256)(unsigned char)(0x80 | ((i & 8) << 2) | (i & 7));
            const float64 bi = v_f32_shuffle_b(bdg, bmk, 0, bdg);
            const float64 neg_a = v_f32_sel_less_i32_b(ilanes, i, -(bi * exp_t) * kk_row, 0.0f);

            float64 m0 = v_f32_sel_eq_i32_b(ilanes, i, 1.0f, 0.0f);
            float64 m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

            const float64 dg0 = v_f32_mov_dual_group_all_b(neg_a, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            M5_WY_ACC4(dg0, 0, 0x80, 0x81, 0x82, 0x83);
            if (i > 4)  M5_WY_ACC4(dg0,  4, 0x84, 0x85, 0x86, 0x87);
            if (i > 8)  M5_WY_ACC4(dg0,  8, 0xa0, 0xa1, 0xa2, 0xa3);
            if (i > 12) M5_WY_ACC4(dg0, 12, 0xa4, 0xa5, 0xa6, 0xa7);
            if (i > 16) {
                const float64 dg1 = v_f32_mov_dual_group_all_b(neg_a, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                M5_WY_ACC4(dg1, 16, 0x80, 0x81, 0x82, 0x83);
                if (i > 20) M5_WY_ACC4(dg1, 20, 0x84, 0x85, 0x86, 0x87);
                if (i > 24) M5_WY_ACC4(dg1, 24, 0xa0, 0xa1, 0xa2, 0xa3);
                if (i > 28) M5_WY_ACC4(dg1, 28, 0xa4, 0xa5, 0xa6, 0xa7);
            }
            if (i > 32) {
                const float64 dg2 = v_f32_mov_dual_group_all_b(neg_a, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                M5_WY_ACC4(dg2, 32, 0x80, 0x81, 0x82, 0x83);
                if (i > 36) M5_WY_ACC4(dg2, 36, 0x84, 0x85, 0x86, 0x87);
                if (i > 40) M5_WY_ACC4(dg2, 40, 0xa0, 0xa1, 0xa2, 0xa3);
                if (i > 44) M5_WY_ACC4(dg2, 44, 0xa4, 0xa5, 0xa6, 0xa7);
            }

            m5_wy_M[i] = (m0 + m1) + (m2 + m3);
            kk_row = kk_next;
            if (++m_cnt == 3) {
                m_cnt = 0;
                ++lt;
            }
        }

        // Phase 3: 4-way interleaved F32->BF16 pack & store of M_inv[0..47] (0 NOPs!) + zero pad [48..63]
        #pragma loop_unroll(1)
        for (int i = 0; i < 48; i += 4) {
            M5_WY_ST4_LO64(M_inv, bh, i, m5_wy_M[i], m5_wy_M[i + 1], m5_wy_M[i + 2], m5_wy_M[i + 3]);
        }
        for (int i = 48; i < 64; ++i) {
            int5 zc = {0, i, bh, 0, 0};
            v_bf16_st_tnsr_partial(zc, M_inv, zb, 63, 0);
        }
    }
}
