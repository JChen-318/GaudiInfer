// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe ZERO-SPILL 2-Token Fused 4D-Chunked RMSNorm + BF16-Scale z-Rescale + Shuffle-LUT Sigmoid + FP8 Quant!
// Eliminates ALL 18 VRF spills of q4e_gdn_norm_sig_q8 AND kills the standalone gdn.z FP8 rescale pass across all 30 GDN layers!
// Tensors (dim 0 fastest):
//   out_c     bf16 [128, C_chunk, N * HV]
//   z_raw     bf16 [C_or_0 + HV*128, T]   (raw FP8 MME output; z read at offset z_off and rescaled in-register!)
//   z_sbf     bf16 [C_or_0 + HV*128]      (natural BF16 per-channel FP8 weight scales)
//   x_sc      f32  [1, T]                 (per-token FP8 activation scale)
//   w         bf16 [128]
//   gated_f8  f8   [HV*128, T]
//   gated_sc  f32  [1, T]
// Index space: [T]. Params: eps (f32).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 gqf_va[64];    // 16 KiB
__local__ bfloat128 gqf_vb[64];    // 16 KiB
__local__ bfloat128 gqf_zsbf[64];  // 16 KiB: preloaded BF16 weight scales for z
__local__ bfloat128 gqf_xtmp[8];   // 2 KiB: [0..3] token A, [4..7] token B
__local__ bfloat128 gqf_ztmp[4];   // 1 KiB: token B rescaled z
__local__ bfloat128 gqf_tab[2];    // 512 B
__local__ bfloat128 gqf_wb;        // 256 B
__local__ bfloat128 gqf_mx[2];     // 512 B
__local__ float64   gqf_inv[2];    // 512 B
__local__ uchar256  gqf_sh[3];     // 768 B -> total 53.5 KiB << 80 KiB VLM!

#define GQF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 gqf_sq_dg(bfloat128 u) {
    float128 q = {0};
    q = v_bf16_mac_acc32_b(u, u, q, 0);
    float64 s = q.v1 + q.v2;
    s += v_f32_mov_dual_group_all_b(s, 0xffffffff, 1, 0, 3, 2, GQF_ALL_DG, s);
    s += v_f32_mov_dual_group_all_b(s, 0xffffffff, 2, 3, 0, 1, GQF_ALL_DG, s);
    return s;
}

static inline float64 gqf_pack_sq4(bfloat128 x0, bfloat128 x1, bfloat128 x2, bfloat128 x3) {
    float64 acc = gqf_sq_dg(x0);
    acc = v_f32_mov_dual_group_b(gqf_sq_dg(x1), 0xffffffff, 0, 1, MkWr(1, 1), acc);
    acc = v_f32_mov_dual_group_b(gqf_sq_dg(x2), 0xffffffff, 0, 2, MkWr(1, 1), acc);
    acc = v_f32_mov_dual_group_b(gqf_sq_dg(x3), 0xffffffff, 0, 3, MkWr(1, 1), acc);
    return acc;
}

#define GQF_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, GQF_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, GQF_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, GQF_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, GQF_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                   \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                   \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                            \
    } while (0)

static inline float64 gqf_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, GQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, GQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define GQF_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                             \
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

// ZERO-SPILL: x0..3 parked in VLM during BF16_SIG4_LUT -> peak ~18 VRF <= 40!
#define GQF_APPLY_NORM_SIG4(Z0, Z1, Z2, Z3, X_OFF, INV_IDX, DST, H_IDX, MX_IDX) do {               \
        bfloat128 __sg0, __sg1, __sg2, __sg3;                                                      \
        {                                                                                          \
            const bfloat128 __t0 = gqf_tab[0], __t1 = gqf_tab[1];                                  \
            BF16_SIG4_LUT((Z0), (Z1), (Z2), (Z3), __t0, __t1, __sg0, __sg1, __sg2, __sg3);         \
        }                                                                                          \
        const float64 __inv = gqf_inv[(INV_IDX)];                                                  \
        const float64 __i0 = v_f32_mov_dual_group_all_b(__inv, 0xffffffff, 0, 0, 0, 0, GQF_ALL_DG, __inv); \
        const float64 __i1 = v_f32_mov_dual_group_all_b(__inv, 0xffffffff, 1, 1, 1, 1, GQF_ALL_DG, __inv); \
        const float64 __i2 = v_f32_mov_dual_group_all_b(__inv, 0xffffffff, 2, 2, 2, 2, GQF_ALL_DG, __inv); \
        const float64 __i3 = v_f32_mov_dual_group_all_b(__inv, 0xffffffff, 3, 3, 3, 3, GQF_ALL_DG, __inv); \
        const float64_pair_t __p0 = {__i0, __i0}, __p1 = {__i1, __i1};                             \
        const float64_pair_t __p2 = {__i2, __i2}, __p3 = {__i3, __i3};                             \
        const bfloat128 __wb = gqf_wb;                                                             \
        const bfloat128 __y0 = (gqf_xtmp[(X_OFF) + 0] * v_convert_f32_to_bf16_all_b(__p0)) * (__wb * __sg0); \
        const bfloat128 __y1 = (gqf_xtmp[(X_OFF) + 1] * v_convert_f32_to_bf16_all_b(__p1)) * (__wb * __sg1); \
        const bfloat128 __y2 = (gqf_xtmp[(X_OFF) + 2] * v_convert_f32_to_bf16_all_b(__p2)) * (__wb * __sg2); \
        const bfloat128 __y3 = (gqf_xtmp[(X_OFF) + 3] * v_convert_f32_to_bf16_all_b(__p3)) * (__wb * __sg3); \
        (DST)[(H_IDX) + 0] = __y0; (DST)[(H_IDX) + 1] = __y1;                                      \
        (DST)[(H_IDX) + 2] = __y2; (DST)[(H_IDX) + 3] = __y3;                                      \
        const bfloat128 __m01 = v_bf16_max_b(v_bf16_abs_b(__y0), v_bf16_abs_b(__y1));              \
        const bfloat128 __m23 = v_bf16_max_b(v_bf16_abs_b(__y2), v_bf16_abs_b(__y3));              \
        gqf_mx[(MX_IDX)] = v_bf16_max_b(gqf_mx[(MX_IDX)], v_bf16_max_b(__m01, __m23));             \
    } while (0)

void main(tensor out_c, tensor z_raw, tensor z_sbf, tensor x_sc, tensor w,
          tensor gated_f8, tensor gated_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int C_chunk = get_dim_size(out_c, 1);
    const int T       = get_dim_size(z_raw, 1);
    const int N       = T / C_chunk;
    const int HV      = get_dim_size(out_c, 2) / N;
    const int z_off   = get_dim_size(z_raw, 0) - (HV << 7);

    {
        bfloat128 t0, t1;
        bf16_sig_lut_init(&t0, &t1);
        gqf_tab[0] = t0;
        gqf_tab[1] = t1;
    }
    int5 wc = {0, 0, 0, 0, 0};
    gqf_wb = v_bf16_ld_tnsr_b(wc, w);
    #pragma loop_unroll(1)
    for (int h = 0; h < HV; ++h) {
        int5 sc = {z_off + (h << 7), 0, 0, 0, 0};
        gqf_zsbf[h] = v_bf16_ld_tnsr_b(sc, z_sbf);
    }

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gqf_sh[0] = *((uchar256*)&c4u);
    gqf_sh[1] = *((uchar256*)&c2u);
    gqf_sh[2] = *((uchar256*)&c1u);
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const int np = HV >> 1;

    int t = start[0];
    #pragma loop_unroll(1)
    for (; t + 1 < end[0]; t += 2) {
        const int ta = t, tb = t + 1;
        const int cia = ta / C_chunk, lta = ta - cia * C_chunk, bh0a = cia * HV;
        const int cib = tb / C_chunk, ltb = tb - cib * C_chunk, bh0b = cib * HV;
        int5 xsca = {0, ta, 0, 0, 0}, xscb = {0, tb, 0, 0, 0};
        const bf16 xsa_s = (bf16)s_f32_ld_g((__global__ float*)gen_addr(xsca, x_sc));
        const bf16 xsb_s = (bf16)s_f32_ld_g((__global__ float*)gen_addr(xscb, x_sc));

        gqf_mx[0] = (bfloat128)0;
        gqf_mx[1] = (bfloat128)0;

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
            gqf_xtmp[0] = xa0; gqf_xtmp[1] = xa1; gqf_xtmp[2] = xa2; gqf_xtmp[3] = xa3;
            gqf_xtmp[4] = xb0; gqf_xtmp[5] = xb1; gqf_xtmp[6] = xb2; gqf_xtmp[7] = xb3;

            float64 acca = gqf_pack_sq4(xa0, xa1, xa2, xa3);
            float64 accb = gqf_pack_sq4(xb0, xb1, xb2, xb3);
            acca += v_f32_mov_group_b(acca, 0xffffffff, grps_, acca);
            accb += v_f32_mov_group_b(accb, 0xffffffff, grps_, accb);
            const uchar256 sc4 = gqf_sh[0], sc2 = gqf_sh[1], sc1 = gqf_sh[2];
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
            gqf_inv[0] = inva;
            gqf_inv[1] = invb;

            const int zb = z_off + (h << 7);
            int5 za0 = {zb, ta, 0, 0, 0}, za1 = {zb + 128, ta, 0, 0, 0};
            int5 za2 = {zb + 256, ta, 0, 0, 0}, za3 = {zb + 384, ta, 0, 0, 0};
            int5 zb0 = {zb, tb, 0, 0, 0}, zb1 = {zb + 128, tb, 0, 0, 0};
            int5 zb2 = {zb + 256, tb, 0, 0, 0}, zb3 = {zb + 384, tb, 0, 0, 0};
            const bfloat128 rza0 = v_bf16_ld_tnsr_b(za0, z_raw, SW_L0CS), rza1 = v_bf16_ld_tnsr_b(za1, z_raw, SW_L0CS);
            const bfloat128 rza2 = v_bf16_ld_tnsr_b(za2, z_raw, SW_L0CS), rza3 = v_bf16_ld_tnsr_b(za3, z_raw, SW_L0CS);
            const bfloat128 rzb0 = v_bf16_ld_tnsr_b(zb0, z_raw, SW_L0CS), rzb1 = v_bf16_ld_tnsr_b(zb1, z_raw, SW_L0CS);
            const bfloat128 rzb2 = v_bf16_ld_tnsr_b(zb2, z_raw, SW_L0CS), rzb3 = v_bf16_ld_tnsr_b(zb3, z_raw, SW_L0CS);
            const bfloat128 ws0 = gqf_zsbf[h + 0], ws1 = gqf_zsbf[h + 1];
            const bfloat128 ws2 = gqf_zsbf[h + 2], ws3 = gqf_zsbf[h + 3];
            const bfloat128 xsa_b = (bfloat128)xsa_s, xsb_b = (bfloat128)xsb_s;
            gqf_ztmp[0] = rzb0 * (ws0 * xsb_b); gqf_ztmp[1] = rzb1 * (ws1 * xsb_b);
            gqf_ztmp[2] = rzb2 * (ws2 * xsb_b); gqf_ztmp[3] = rzb3 * (ws3 * xsb_b);
            const bfloat128 z0a = rza0 * (ws0 * xsa_b), z1a = rza1 * (ws1 * xsa_b);
            const bfloat128 z2a = rza2 * (ws2 * xsa_b), z3a = rza3 * (ws3 * xsa_b);

            GQF_APPLY_NORM_SIG4(z0a, z1a, z2a, z3a, 0, 0, gqf_va, h, 0);
            GQF_APPLY_NORM_SIG4(gqf_ztmp[0], gqf_ztmp[1], gqf_ztmp[2], gqf_ztmp[3], 4, 1, gqf_vb, h, 1);
        }

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(gqf_mx[0]);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(gqf_mx[1]);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2);
        float64 mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        GQF_MAX64_2(ma64, mb64, gqf_sh[0], gqf_sh[1], gqf_sh[2]);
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
            GQF_PAIR256_2(gqf_va[p * 2] * inv_ba, gqf_va[p * 2 + 1] * inv_ba,
                          gqf_vb[p * 2] * inv_bb, gqf_vb[p * 2 + 1] * inv_bb, fa, fb);
            int5 oca = {p << 8, ta, 0, 0, 0}, ocb = {p << 8, tb, 0, 0, 0};
            v_f8_st_tnsr(oca, gated_f8, fa);
            v_f8_st_tnsr(ocb, gated_f8, fb);
        }
    }
    if (t < end[0]) {
        const int cia = t / C_chunk, lta = t - cia * C_chunk, bh0a = cia * HV;
        int5 xsca = {0, t, 0, 0, 0};
        const bf16 xsa_s = (bf16)s_f32_ld_g((__global__ float*)gen_addr(xsca, x_sc));
        gqf_mx[0] = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int h = 0; h < HV; h += 4) {
            int5 ca0 = {0, lta, bh0a + h, 0, 0},     ca1 = {0, lta, bh0a + h + 1, 0, 0};
            int5 ca2 = {0, lta, bh0a + h + 2, 0, 0}, ca3 = {0, lta, bh0a + h + 3, 0, 0};
            const bfloat128 xa0 = v_bf16_ld_tnsr_b(ca0, out_c, SW_L0CS), xa1 = v_bf16_ld_tnsr_b(ca1, out_c, SW_L0CS);
            const bfloat128 xa2 = v_bf16_ld_tnsr_b(ca2, out_c, SW_L0CS), xa3 = v_bf16_ld_tnsr_b(ca3, out_c, SW_L0CS);
            gqf_xtmp[0] = xa0; gqf_xtmp[1] = xa1; gqf_xtmp[2] = xa2; gqf_xtmp[3] = xa3;
            float64 acca = gqf_pack_sq4(xa0, xa1, xa2, xa3);
            acca += v_f32_mov_group_b(acca, 0xffffffff, grps_, acca);
            acca += v_f32_shuffle_b(acca, gqf_sh[0], 0, acca);
            acca += v_f32_shuffle_b(acca, gqf_sh[1], 0, acca);
            acca += v_f32_shuffle_b(acca, gqf_sh[2], 0, acca);
            acca = v_f32_mac_b(acca, (float64)(1.0f / 128.0f), (float64)eps);
            float64 inva = as_float64((int64)0x5f3759df - (as_int64(acca) >> 1));
            const float64 haa = 0.5f * acca;
            inva = inva * (1.5f - haa * inva * inva);
            inva = inva * (1.5f - haa * inva * inva);
            gqf_inv[0] = inva;
            const int zb = z_off + (h << 7);
            int5 za0 = {zb, t, 0, 0, 0}, za1 = {zb + 128, t, 0, 0, 0};
            int5 za2 = {zb + 256, t, 0, 0, 0}, za3 = {zb + 384, t, 0, 0, 0};
            const bfloat128 xsa_b = (bfloat128)xsa_s;
            const bfloat128 z0a = v_bf16_ld_tnsr_b(za0, z_raw, SW_L0CS) * (gqf_zsbf[h + 0] * xsa_b);
            const bfloat128 z1a = v_bf16_ld_tnsr_b(za1, z_raw, SW_L0CS) * (gqf_zsbf[h + 1] * xsa_b);
            const bfloat128 z2a = v_bf16_ld_tnsr_b(za2, z_raw, SW_L0CS) * (gqf_zsbf[h + 2] * xsa_b);
            const bfloat128 z3a = v_bf16_ld_tnsr_b(za3, z_raw, SW_L0CS) * (gqf_zsbf[h + 3] * xsa_b);
            GQF_APPLY_NORM_SIG4(z0a, z1a, z2a, z3a, 0, 0, gqf_va, h, 0);
        }
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(gqf_mx[0]);
        const float64 m64 = gqf_max64(v_f32_max_b(mf.v1, mf.v2), gqf_sh[0], gqf_sh[1], gqf_sh[2]);
        const float64 sc = (m64 + 1e-8f) * (1.0f / 240.0f);
        float64 iv = as_float64((int64)0x7ef311c3 - as_int64(sc));
        iv = iv * (2.0f - sc * iv); iv = iv * (2.0f - sc * iv); iv = iv * (2.0f - sc * iv);
        const float64_pair_t ip = {iv, iv};
        const bfloat128 ib = v_convert_f32_to_bf16_all_b(ip);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, gated_sc, sc);
        #pragma loop_unroll(1)
        for (int p = 0; p < np; p += 2) {
            minifloat256 f0, f1;
            GQF_PAIR256_2(gqf_va[p * 2] * ib,       gqf_va[p * 2 + 1] * ib,
                          gqf_va[(p + 1) * 2] * ib, gqf_va[(p + 1) * 2 + 1] * ib, f0, f1);
            int5 o0 = {p << 8, t, 0, 0, 0}, o1 = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(o0, gated_f8, f0);
            v_f8_st_tnsr(o1, gated_f8, f1);
        }
    }
}
