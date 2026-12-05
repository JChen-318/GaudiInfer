// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused QSA SDPA Output Concat + Transpose + Sigmoid Gate + Dynamic Per-Token FP8 E4M3 Quant!
// Wave-4 ZERO-SPILL Dual-SWP:
//  - Continuous 1-head-ahead dual prefetch across BOTH oh0 and oh1 + gate (8 loads = 2 KiB/TPC in-flight!)
//  - Seamless handoff from oh0 tail (h=G-1) into oh1 prologue (h=0) -> 23/24 heads 100% HBM-latency hidden!
//  - Moves shuffle masks to VLM (qgq_sh[3]) -> ZERO VRF spills!
// Tensors (dim 0 fastest):
//   oh0      bf16 [D=256, T, G=12]
//   oh1      bf16 [D=256, T, G=12]
//   gate     bf16 [6144, T]
//   gated_f8 f8   [6144, T]
//   gated_sc f32  [1, T]
// Index space: [T]. Params: none.
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 qgq_va[48];  // 12 KiB
__local__ bfloat128 qgq_vb[48];  // 12 KiB
__local__ uchar256  qgq_sh[3];   // 768 B (total 24.75 KiB << 80 KiB VLM)

#define QGQ_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define QGQ_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, QGQ_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, QGQ_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, QGQ_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, QGQ_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                   \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                   \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                            \
    } while (0)

static inline float64 qgq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, QGQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, QGQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define QGQ_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                             \
        const minifloat256 sp0_ = v_convert_bf16_to_f8_b((A0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp1_ = v_convert_bf16_to_f8_b((B0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp2_ = v_convert_bf16_to_f8_b((A1), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp3_ = v_convert_bf16_to_f8_b((B1), 0, SW_CLIP_FP, (minifloat256)0);    \
        minifloat256 p0_ = v_f8_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p1_ = v_f8_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p2_ = v_f8_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p3_ = v_f8_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        p0_ = v_f8_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                    \
        p1_ = v_f8_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                    \
        p2_ = v_f8_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                    \
        p3_ = v_f8_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                    \
        p0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, (minifloat256)0);                         \
        p1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, (minifloat256)0);                         \
        p2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, (minifloat256)0);                         \
        p3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, (minifloat256)0);                         \
        p0_ = v_f8_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                       \
        p2_ = v_f8_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                       \
        (OUT0) = v_f8_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                    \
        (OUT1) = v_f8_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                    \
    } while (0)

#define QGQ_LOAD_2TOK(OH_T, H_IDX, GCOL, A0, A1, A2, A3, G0, G1, G2, G3) do {                      \
        int5 __a0 = {0, t,     (H_IDX), 0, 0}, __a1 = {128, t,     (H_IDX), 0, 0};                 \
        int5 __a2 = {0, t + 1, (H_IDX), 0, 0}, __a3 = {128, t + 1, (H_IDX), 0, 0};                 \
        int5 __g0 = {(GCOL),     t,     0, 0, 0}, __g1 = {(GCOL) + 128, t,     0, 0, 0};           \
        int5 __g2 = {(GCOL),     t + 1, 0, 0, 0}, __g3 = {(GCOL) + 128, t + 1, 0, 0, 0};           \
        (A0) = v_bf16_ld_tnsr_b(__a0, (OH_T), SW_L0CS);                                            \
        (A1) = v_bf16_ld_tnsr_b(__a1, (OH_T), SW_L0CS);                                            \
        (A2) = v_bf16_ld_tnsr_b(__a2, (OH_T), SW_L0CS);                                            \
        (A3) = v_bf16_ld_tnsr_b(__a3, (OH_T), SW_L0CS);                                            \
        (G0) = v_bf16_ld_tnsr_b(__g0, gate,   SW_L0CS);                                            \
        (G1) = v_bf16_ld_tnsr_b(__g1, gate,   SW_L0CS);                                            \
        (G2) = v_bf16_ld_tnsr_b(__g2, gate,   SW_L0CS);                                            \
        (G3) = v_bf16_ld_tnsr_b(__g3, gate,   SW_L0CS);                                            \
    } while (0)

#define QGQ_PROC_2TOK(A0, A1, A2, A3, G0, G1, G2, G3, VI) do {                                     \
        bfloat128 __s0, __s1, __s2, __s3;                                                          \
        BF16_SIG4_LUT((G0), (G1), (G2), (G3), tab0, tab1, __s0, __s1, __s2, __s3);                 \
        const bfloat128 __y0 = (A0) * __s0, __y1 = (A1) * __s1;                                    \
        const bfloat128 __y2 = (A2) * __s2, __y3 = (A3) * __s3;                                    \
        qgq_va[(VI)] = __y0; qgq_va[(VI) + 1] = __y1;                                              \
        qgq_vb[(VI)] = __y2; qgq_vb[(VI) + 1] = __y3;                                              \
        mxa = v_bf16_max_b(mxa, v_bf16_max_b(v_bf16_abs_b(__y0), v_bf16_abs_b(__y1)));             \
        mxb = v_bf16_max_b(mxb, v_bf16_max_b(v_bf16_abs_b(__y2), v_bf16_abs_b(__y3)));             \
    } while (0)

void main(tensor oh0, tensor oh1, tensor gate, tensor gated_f8, tensor gated_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int G  = get_dim_size(oh0, 2);  // 12 or 8
    const int NH = G << 1;                // 24 or 16

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    qgq_sh[0] = *((uchar256*)&c4u);
    qgq_sh[1] = *((uchar256*)&c2u);
    qgq_sh[2] = *((uchar256*)&c1u);

    int t = start[0];
    #pragma loop_unroll(1)
    for (; t + 1 < end[0]; t += 2) {
        bfloat128 mxa = (bfloat128)0, mxb = (bfloat128)0;
        bfloat128 a0, a1, a2, a3, g0, g1, g2, g3;
        QGQ_LOAD_2TOK(oh0, 0, 0, a0, a1, a2, a3, g0, g1, g2, g3);

        // Group 0: heads 0..G-2 with 1-head-ahead dual prefetch
        #pragma loop_unroll(1)
        for (int h = 0; h < G - 1; ++h) {
            bfloat128 na0, na1, na2, na3, ng0, ng1, ng2, ng3;
            QGQ_LOAD_2TOK(oh0, h + 1, (h + 1) << 8, na0, na1, na2, na3, ng0, ng1, ng2, ng3);
            QGQ_PROC_2TOK(a0, a1, a2, a3, g0, g1, g2, g3, h << 1);
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            g0 = ng0; g1 = ng1; g2 = ng2; g3 = ng3;
        }
        // Group 0 tail (h = G-1) overlaps with Group 1 prologue (oh1, h = 0)!
        {
            bfloat128 na0, na1, na2, na3, ng0, ng1, ng2, ng3;
            QGQ_LOAD_2TOK(oh1, 0, G << 8, na0, na1, na2, na3, ng0, ng1, ng2, ng3);
            QGQ_PROC_2TOK(a0, a1, a2, a3, g0, g1, g2, g3, (G - 1) << 1);
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            g0 = ng0; g1 = ng1; g2 = ng2; g3 = ng3;
        }
        // Group 1: heads 0..G-2 from oh1 with 1-head-ahead dual prefetch
        #pragma loop_unroll(1)
        for (int h = 0; h < G - 1; ++h) {
            bfloat128 na0, na1, na2, na3, ng0, ng1, ng2, ng3;
            QGQ_LOAD_2TOK(oh1, h + 1, (G + h + 1) << 8, na0, na1, na2, na3, ng0, ng1, ng2, ng3);
            QGQ_PROC_2TOK(a0, a1, a2, a3, g0, g1, g2, g3, (G + h) << 1);
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            g0 = ng0; g1 = ng1; g2 = ng2; g3 = ng3;
        }
        QGQ_PROC_2TOK(a0, a1, a2, a3, g0, g1, g2, g3, (2 * G - 1) << 1);

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mxa);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mxb);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2);
        float64 mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        QGQ_MAX64_2(ma64, mb64, qgq_sh[0], qgq_sh[1], qgq_sh[2]);
        const float64 sca = (ma64 + 1e-8f) * (1.0f / 240.0f);
        const float64 scb = (mb64 + 1e-8f) * (1.0f / 240.0f);
        float64 inva = as_float64((int64)0x7ef311c3 - as_int64(sca));
        float64 invb = as_float64((int64)0x7ef311c3 - as_int64(scb));
        inva = inva * (2.0f - sca * inva); invb = invb * (2.0f - scb * invb);
        inva = inva * (2.0f - sca * inva); invb = invb * (2.0f - scb * invb);
        inva = inva * (2.0f - sca * inva); invb = invb * (2.0f - scb * invb);
        const float64_pair_t ipa = {inva, inva}, ipb = {invb, invb};
        const bfloat128 inv_ba = v_convert_f32_to_bf16_all_b(ipa);
        const bfloat128 inv_bb = v_convert_f32_to_bf16_all_b(ipb);

        int5 scca = {0, t, 0, 0, 0}, sccb = {0, t + 1, 0, 0, 0};
        v_f32_st_tnsr(scca, gated_sc, sca);
        v_f32_st_tnsr(sccb, gated_sc, scb);

        #pragma loop_unroll(1)
        for (int p = 0; p < NH; ++p) {
            minifloat256 fa, fb;
            QGQ_PAIR256_2(qgq_va[p * 2] * inv_ba, qgq_va[p * 2 + 1] * inv_ba,
                          qgq_vb[p * 2] * inv_bb, qgq_vb[p * 2 + 1] * inv_bb, fa, fb);
            int5 oca = {p << 8, t, 0, 0, 0}, ocb = {p << 8, t + 1, 0, 0, 0};
            v_f8_st_tnsr(oca, gated_f8, fa);
            v_f8_st_tnsr(ocb, gated_f8, fb);
        }
    }
    if (t < end[0]) {
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < G; h += 2) {
            const int gcol = h << 8;
            int5 a0c = {0, t, h, 0, 0}, a1c = {128, t, h, 0, 0}, a2c = {0, t, h + 1, 0, 0}, a3c = {128, t, h + 1, 0, 0};
            int5 g0c = {gcol, t, 0, 0, 0}, g1c = {gcol + 128, t, 0, 0, 0}, g2c = {gcol + 256, t, 0, 0, 0}, g3c = {gcol + 384, t, 0, 0, 0};
            const bfloat128 a0 = v_bf16_ld_tnsr_b(a0c, oh0, SW_L0CS), a1 = v_bf16_ld_tnsr_b(a1c, oh0, SW_L0CS);
            const bfloat128 a2 = v_bf16_ld_tnsr_b(a2c, oh0, SW_L0CS), a3 = v_bf16_ld_tnsr_b(a3c, oh0, SW_L0CS);
            const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gate, SW_L0CS), g1 = v_bf16_ld_tnsr_b(g1c, gate, SW_L0CS);
            const bfloat128 g2 = v_bf16_ld_tnsr_b(g2c, gate, SW_L0CS), g3 = v_bf16_ld_tnsr_b(g3c, gate, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            const bfloat128 y0 = a0 * s0, y1 = a1 * s1, y2 = a2 * s2, y3 = a3 * s3;
            const int vi = h << 1;
            qgq_va[vi] = y0; qgq_va[vi + 1] = y1; qgq_va[vi + 2] = y2; qgq_va[vi + 3] = y3;
            mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
            mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
        }
        #pragma loop_unroll(1)
        for (int h = 0; h < G; h += 2) {
            const int gcol = (G + h) << 8;
            int5 a0c = {0, t, h, 0, 0}, a1c = {128, t, h, 0, 0}, a2c = {0, t, h + 1, 0, 0}, a3c = {128, t, h + 1, 0, 0};
            int5 g0c = {gcol, t, 0, 0, 0}, g1c = {gcol + 128, t, 0, 0, 0}, g2c = {gcol + 256, t, 0, 0, 0}, g3c = {gcol + 384, t, 0, 0, 0};
            const bfloat128 a0 = v_bf16_ld_tnsr_b(a0c, oh1, SW_L0CS), a1 = v_bf16_ld_tnsr_b(a1c, oh1, SW_L0CS);
            const bfloat128 a2 = v_bf16_ld_tnsr_b(a2c, oh1, SW_L0CS), a3 = v_bf16_ld_tnsr_b(a3c, oh1, SW_L0CS);
            const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gate, SW_L0CS), g1 = v_bf16_ld_tnsr_b(g1c, gate, SW_L0CS);
            const bfloat128 g2 = v_bf16_ld_tnsr_b(g2c, gate, SW_L0CS), g3 = v_bf16_ld_tnsr_b(g3c, gate, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            const bfloat128 y0 = a0 * s0, y1 = a1 * s1, y2 = a2 * s2, y3 = a3 * s3;
            const int vi = (G + h) << 1;
            qgq_va[vi] = y0; qgq_va[vi + 1] = y1; qgq_va[vi + 2] = y2; qgq_va[vi + 3] = y3;
            mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
            mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = qgq_max64(v_f32_max_b(mxf.v1, mxf.v2), qgq_sh[0], qgq_sh[1], qgq_sh[2]);
        const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, gated_sc, sc_v);
        #pragma loop_unroll(1)
        for (int p = 0; p < NH; p += 2) {
            minifloat256 f0, f1;
            QGQ_PAIR256_2(qgq_va[p * 2] * inv_b, qgq_va[p * 2 + 1] * inv_b,
                          qgq_va[p * 2 + 2] * inv_b, qgq_va[p * 2 + 3] * inv_b, f0, f1);
            int5 o0 = {p << 8, t, 0, 0, 0}, o1 = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(o0, gated_f8, f0);
            v_f8_st_tnsr(o1, gated_f8, f1);
        }
    }
}
