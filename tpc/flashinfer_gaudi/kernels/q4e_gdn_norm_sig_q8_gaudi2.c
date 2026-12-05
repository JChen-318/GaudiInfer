// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp GDN ZERO-COPY, B-Batched fused 4D-chunked RMSNorm + 10-op Shuffle-LUT Sigmoid + 2-Token FP8 Quant!
// Wave-4B 40-VRF-safe ZERO-SPILL Dual-Prefetch:
//  - Keeps fast 2-token interleaved acca/accb reduction & 2-way NR rsqrt!
//  - Moves c4/c2/c1 shuffle masks to VLM (gq8_sh[3]) -> frees 3 persistent VRF regs!
//  - Issues z0a..z3a AND z0b..z3b together (8 HBM loads = 2 KiB/TPC in-flight!) and parks z0b..z3b in gq8_ztmp[4]
//    BEFORE acca/accb rsqrt + SIG4(ta) -> completely hides z0b..z3b HBM latency with ZERO extra VRF pressure!
// Tensors (dim 0 fastest):
//   out_c    bf16 [128, C_chunk, N_seq * B * HV]
//   qkvz     bf16 [C + HV*128, B * L_seq]
//   w        bf16 [128]
//   gated_f8 f8   [HV*128, B * L_seq]
//   gated_sc f32  [1, B * L_seq]
// Index space: [T]. Params: eps (f32), B (i32; 1 if single-seq).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 gq8_va[64];   // 16 KiB
__local__ bfloat128 gq8_vb[64];   // 16 KiB
__local__ bfloat128 gq8_xtmp[4];  // 1 KiB
__local__ bfloat128 gq8_ztmp[4];  // 1 KiB
__local__ float64   gq8_invb;     // 256 B
__local__ uchar256  gq8_sh[3];    // 768 B (total 35 KiB << 80 KiB VLM)

#define GQ8_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define GQ8_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                   \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                   \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                            \
    } while (0)

static inline float64 gq8_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 gq8_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

#define GQ8_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                             \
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

#define GQ8_PACK_SQ4(X0, X1, X2, X3, ACC_OUT) do {                                                 \
        float128 __s0 = {0}, __s1 = {0}, __s2 = {0}, __s3 = {0};                                   \
        __s0 = v_bf16_mac_acc32_b((X0), (X0), __s0, 0); __s1 = v_bf16_mac_acc32_b((X1), (X1), __s1, 0); \
        __s2 = v_bf16_mac_acc32_b((X2), (X2), __s2, 0); __s3 = v_bf16_mac_acc32_b((X3), (X3), __s3, 0); \
        float64 __q0 = __s0.v1 + __s0.v2, __q1 = __s1.v1 + __s1.v2;                                \
        float64 __q2 = __s2.v1 + __s2.v2, __q3 = __s3.v1 + __s3.v2;                                \
        __q0 += v_f32_mov_dual_group_all_b(__q0, 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, __q0);        \
        __q1 += v_f32_mov_dual_group_all_b(__q1, 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, __q1);        \
        __q2 += v_f32_mov_dual_group_all_b(__q2, 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, __q2);        \
        __q3 += v_f32_mov_dual_group_all_b(__q3, 0xffffffff, 1, 0, 3, 2, GQ8_ALL_DG, __q3);        \
        __q0 += v_f32_mov_dual_group_all_b(__q0, 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, __q0);        \
        __q1 += v_f32_mov_dual_group_all_b(__q1, 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, __q1);        \
        __q2 += v_f32_mov_dual_group_all_b(__q2, 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, __q2);        \
        __q3 += v_f32_mov_dual_group_all_b(__q3, 0xffffffff, 2, 3, 0, 1, GQ8_ALL_DG, __q3);        \
        float64 __a = __q0;                                                                        \
        __a = v_f32_mov_dual_group_b(__q1, 0xffffffff, 0, 1, MkWr(1, 1), __a);                     \
        __a = v_f32_mov_dual_group_b(__q2, 0xffffffff, 0, 2, MkWr(1, 1), __a);                     \
        (ACC_OUT) = v_f32_mov_dual_group_b(__q3, 0xffffffff, 0, 3, MkWr(1, 1), __a);               \
    } while (0)

#define GQ8_APPLY_NORM_SIG4(X0, X1, X2, X3, Z0, Z1, Z2, Z3, INV, DST, H_IDX, MX) do {              \
        bfloat128 __sg0, __sg1, __sg2, __sg3;                                                      \
        BF16_SIG4_LUT((Z0), (Z1), (Z2), (Z3), tab0, tab1, __sg0, __sg1, __sg2, __sg3);             \
        const float64 __i0 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 0, 0, 0, 0, GQ8_ALL_DG, (INV)); \
        const float64 __i1 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 1, 1, 1, 1, GQ8_ALL_DG, (INV)); \
        const float64 __i2 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 2, 2, 2, 2, GQ8_ALL_DG, (INV)); \
        const float64 __i3 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 3, 3, 3, 3, GQ8_ALL_DG, (INV)); \
        const float64_pair_t __p0 = {__i0, __i0}, __p1 = {__i1, __i1}, __p2 = {__i2, __i2}, __p3 = {__i3, __i3}; \
        const bfloat128 __y0 = ((X0) * v_convert_f32_to_bf16_all_b(__p0)) * (wb * __sg0);          \
        const bfloat128 __y1 = ((X1) * v_convert_f32_to_bf16_all_b(__p1)) * (wb * __sg1);          \
        const bfloat128 __y2 = ((X2) * v_convert_f32_to_bf16_all_b(__p2)) * (wb * __sg2);          \
        const bfloat128 __y3 = ((X3) * v_convert_f32_to_bf16_all_b(__p3)) * (wb * __sg3);          \
        (DST)[(H_IDX) + 0] = __y0; (DST)[(H_IDX) + 1] = __y1;                                      \
        (DST)[(H_IDX) + 2] = __y2; (DST)[(H_IDX) + 3] = __y3;                                      \
        (MX) = v_bf16_max_b((MX), v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(__y0), v_bf16_abs_b(__y1)), \
                                               v_bf16_max_b(v_bf16_abs_b(__y2), v_bf16_abs_b(__y3)))); \
    } while (0)

void main(tensor out_c, tensor qkvz, tensor w, tensor gated_f8, tensor gated_sc, float eps, int B)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int C_chunk = get_dim_size(out_c, 1);
    const int T_tot   = get_dim_size(qkvz, 1);
    const int B_use   = B > 0 ? B : 1;
    const int L_seq   = T_tot / B_use;
    const int N_tot   = T_tot / C_chunk;
    const int HV      = get_dim_size(out_c, 2) / N_tot;
    const int z_off   = get_dim_size(qkvz, 0) - (HV << 7);

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, w);
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gq8_sh[0] = *((uchar256*)&c4u);
    gq8_sh[1] = *((uchar256*)&c2u);
    gq8_sh[2] = *((uchar256*)&c1u);
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const int np = HV >> 1;

    int t = start[0];
    #pragma loop_unroll(1)
    for (; t + 1 < end[0]; t += 2) {
        const int ta = t, tb = t + 1;
        const int ba = (B_use == 1) ? 0 : (ta / L_seq), lta_s = (B_use == 1) ? ta : (ta - ba * L_seq);
        const int lcia = lta_s / C_chunk, lta = lta_s - lcia * C_chunk, bh0a = (lcia * B_use + ba) * HV;
        const int bb = (B_use == 1) ? 0 : (tb / L_seq), ltb_s = (B_use == 1) ? tb : (tb - bb * L_seq);
        const int lcib = ltb_s / C_chunk, ltb = ltb_s - lcib * C_chunk, bh0b = (lcib * B_use + bb) * HV;

        bfloat128 mxa = (bfloat128)0, mxb = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < HV; h += 4) {
            int5 ca0 = {0, lta, bh0a + h, 0, 0},     ca1 = {0, lta, bh0a + h + 1, 0, 0};
            int5 ca2 = {0, lta, bh0a + h + 2, 0, 0}, ca3 = {0, lta, bh0a + h + 3, 0, 0};
            int5 cb0 = {0, ltb, bh0b + h, 0, 0},     cb1 = {0, ltb, bh0b + h + 1, 0, 0};
            int5 cb2 = {0, ltb, bh0b + h + 2, 0, 0}, cb3 = {0, ltb, bh0b + h + 3, 0, 0};
            const bfloat128 xa0 = v_bf16_ld_tnsr_b(ca0, out_c, SW_L0CS), xa1 = v_bf16_ld_tnsr_b(ca1, out_c, SW_L0CS);
            const bfloat128 xa2 = v_bf16_ld_tnsr_b(ca2, out_c, SW_L0CS), xa3 = v_bf16_ld_tnsr_b(ca3, out_c, SW_L0CS);
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(cb0, out_c, SW_L0CS), xb1 = v_bf16_ld_tnsr_b(cb1, out_c, SW_L0CS);
            const bfloat128 xb2 = v_bf16_ld_tnsr_b(cb2, out_c, SW_L0CS), xb3 = v_bf16_ld_tnsr_b(cb3, out_c, SW_L0CS);

            float64 acca, accb;
            GQ8_PACK_SQ4(xa0, xa1, xa2, xa3, acca);
            GQ8_PACK_SQ4(xb0, xb1, xb2, xb3, accb);
            gq8_xtmp[0] = xb0; gq8_xtmp[1] = xb1; gq8_xtmp[2] = xb2; gq8_xtmp[3] = xb3;

            const int zb = z_off + (h << 7);
            int5 za0 = {zb, ta, 0, 0, 0}, za1 = {zb + 128, ta, 0, 0, 0};
            int5 za2 = {zb + 256, ta, 0, 0, 0}, za3 = {zb + 384, ta, 0, 0, 0};
            int5 zb0 = {zb, tb, 0, 0, 0}, zb1 = {zb + 128, tb, 0, 0, 0};
            int5 zb2 = {zb + 256, tb, 0, 0, 0}, zb3 = {zb + 384, tb, 0, 0, 0};
            const bfloat128 z0a = v_bf16_ld_tnsr_b(za0, qkvz, SW_L0CS), z1a = v_bf16_ld_tnsr_b(za1, qkvz, SW_L0CS);
            const bfloat128 z2a = v_bf16_ld_tnsr_b(za2, qkvz, SW_L0CS), z3a = v_bf16_ld_tnsr_b(za3, qkvz, SW_L0CS);
            gq8_ztmp[0] = v_bf16_ld_tnsr_b(zb0, qkvz, SW_L0CS);
            gq8_ztmp[1] = v_bf16_ld_tnsr_b(zb1, qkvz, SW_L0CS);
            gq8_ztmp[2] = v_bf16_ld_tnsr_b(zb2, qkvz, SW_L0CS);
            gq8_ztmp[3] = v_bf16_ld_tnsr_b(zb3, qkvz, SW_L0CS);

            acca += v_f32_mov_group_b(acca, 0xffffffff, grps_, acca);
            accb += v_f32_mov_group_b(accb, 0xffffffff, grps_, accb);
            const uchar256 sc4 = gq8_sh[0], sc2 = gq8_sh[1], sc1 = gq8_sh[2];
            acca += v_f32_shuffle_b(acca, sc4, 0, acca); accb += v_f32_shuffle_b(accb, sc4, 0, accb);
            acca += v_f32_shuffle_b(acca, sc2, 0, acca); accb += v_f32_shuffle_b(accb, sc2, 0, accb);
            acca += v_f32_shuffle_b(acca, sc1, 0, acca); accb += v_f32_shuffle_b(accb, sc1, 0, accb);
            acca = v_f32_mac_b(acca, (float64)(1.0f / 128.0f), (float64)eps);
            accb = v_f32_mac_b(accb, (float64)(1.0f / 128.0f), (float64)eps);
            float64 inva = as_float64((int64)0x5f3759df - (as_int64(acca) >> 1));
            float64 invb = as_float64((int64)0x5f3759df - (as_int64(accb) >> 1));
            const float64 haa = 0.5f * acca, hab = 0.5f * accb;
            inva = inva * (1.5f - haa * inva * inva); invb = invb * (1.5f - hab * invb * invb);
            inva = inva * (1.5f - haa * inva * inva); invb = invb * (1.5f - hab * invb * invb);
            gq8_invb = invb;

            GQ8_APPLY_NORM_SIG4(xa0, xa1, xa2, xa3, z0a, z1a, z2a, z3a, inva, gq8_va, h, mxa);
            GQ8_APPLY_NORM_SIG4(gq8_xtmp[0], gq8_xtmp[1], gq8_xtmp[2], gq8_xtmp[3],
                                gq8_ztmp[0], gq8_ztmp[1], gq8_ztmp[2], gq8_ztmp[3], gq8_invb, gq8_vb, h, mxb);
        }

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mxa);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mxb);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2);
        float64 mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        GQ8_MAX64_2(ma64, mb64, gq8_sh[0], gq8_sh[1], gq8_sh[2]);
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

        int5 scca = {0, ta, 0, 0, 0}, sccb = {0, tb, 0, 0, 0};
        v_f32_st_tnsr(scca, gated_sc, sca);
        v_f32_st_tnsr(sccb, gated_sc, scb);

        #pragma loop_unroll(1)
        for (int p = 0; p < np; ++p) {
            minifloat256 fa, fb;
            GQ8_PAIR256_2(gq8_va[p * 2] * inv_ba, gq8_va[p * 2 + 1] * inv_ba,
                          gq8_vb[p * 2] * inv_bb, gq8_vb[p * 2 + 1] * inv_bb, fa, fb);
            int5 oca = {p << 8, ta, 0, 0, 0}, ocb = {p << 8, tb, 0, 0, 0};
            v_f8_st_tnsr(oca, gated_f8, fa);
            v_f8_st_tnsr(ocb, gated_f8, fb);
        }
    }
    if (t < end[0]) {
        const int ba = (B_use == 1) ? 0 : (t / L_seq), lta_s = (B_use == 1) ? t : (t - ba * L_seq);
        const int lcia = lta_s / C_chunk, lta = lta_s - lcia * C_chunk, bh0a = (lcia * B_use + ba) * HV;
        bfloat128 mx = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < HV; h += 4) {
            int5 ca0 = {0, lta, bh0a + h, 0, 0},     ca1 = {0, lta, bh0a + h + 1, 0, 0};
            int5 ca2 = {0, lta, bh0a + h + 2, 0, 0}, ca3 = {0, lta, bh0a + h + 3, 0, 0};
            const bfloat128 xa0 = v_bf16_ld_tnsr_b(ca0, out_c, SW_L0CS), xa1 = v_bf16_ld_tnsr_b(ca1, out_c, SW_L0CS);
            const bfloat128 xa2 = v_bf16_ld_tnsr_b(ca2, out_c, SW_L0CS), xa3 = v_bf16_ld_tnsr_b(ca3, out_c, SW_L0CS);
            float64 acca;
            GQ8_PACK_SQ4(xa0, xa1, xa2, xa3, acca);
            const int zb = z_off + (h << 7);
            int5 za0 = {zb, t, 0, 0, 0}, za1 = {zb + 128, t, 0, 0, 0};
            int5 za2 = {zb + 256, t, 0, 0, 0}, za3 = {zb + 384, t, 0, 0, 0};
            const bfloat128 z0a = v_bf16_ld_tnsr_b(za0, qkvz, SW_L0CS), z1a = v_bf16_ld_tnsr_b(za1, qkvz, SW_L0CS);
            const bfloat128 z2a = v_bf16_ld_tnsr_b(za2, qkvz, SW_L0CS), z3a = v_bf16_ld_tnsr_b(za3, qkvz, SW_L0CS);
            acca += v_f32_mov_group_b(acca, 0xffffffff, grps_, acca);
            acca += v_f32_shuffle_b(acca, gq8_sh[0], 0, acca);
            acca += v_f32_shuffle_b(acca, gq8_sh[1], 0, acca);
            acca += v_f32_shuffle_b(acca, gq8_sh[2], 0, acca);
            acca = v_f32_mac_b(acca, (float64)(1.0f / 128.0f), (float64)eps);
            float64 inva = as_float64((int64)0x5f3759df - (as_int64(acca) >> 1));
            const float64 haa = 0.5f * acca;
            inva = inva * (1.5f - haa * inva * inva);
            inva = inva * (1.5f - haa * inva * inva);
            GQ8_APPLY_NORM_SIG4(xa0, xa1, xa2, xa3, z0a, z1a, z2a, z3a, inva, gq8_va, h, mx);
        }
        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx);
        const float64 m64 = gq8_max64(v_f32_max_b(mfa.v1, mfa.v2), gq8_sh[0], gq8_sh[1], gq8_sh[2]);
        const float64 sc = (m64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(sc));
        inv = inv * (2.0f - sc * inv); inv = inv * (2.0f - sc * inv); inv = inv * (2.0f - sc * inv);
        const float64_pair_t ip = {inv, inv};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ip);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, gated_sc, sc);
        for (int p = 0; p < np; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, gated_f8, gq8_pair256(gq8_va[p * 2] * inv_b, gq8_va[p * 2 + 1] * inv_b));
        }
    }
}
