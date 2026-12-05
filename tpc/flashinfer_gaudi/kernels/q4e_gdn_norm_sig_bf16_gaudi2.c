// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp GDN output gated RMSNorm with SIGMOID gate (Qwen4ExpTextRMSNormGated, output_gate_type="sigmoid").
//   normed = bf16(rms_norm_f32(core[h]) * w)  (NOTE: w is 1-centered, NOT 1+w!)
//   out[h] = bf16(normed * sigmoid(z[h]))
// 4-head interleaved SUM64_4 + RSQRT4 + 128-wide native BF16 SIG4 + 2-deep SWP (fully hides 4-cycle VPU latency!).
// Tensors (dim 0 fastest): core bf16 [128, HV, T], z bf16 [HV*128, T], w bf16 [128], out bf16 [HV*128, T].
// Index space: [HV, T]. Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define GNS_SUM64_4(X0, X1, X2, X3) do {                                                            \
        const int all_ = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                         SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;  \
        const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |     \
                          SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;                                    \
        (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_, (X0));               \
        (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_, (X1));               \
        (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, all_, (X2));               \
        (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, all_, (X3));               \
        (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_, (X0));               \
        (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_, (X1));               \
        (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, all_, (X2));               \
        (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, all_, (X3));               \
        (X0) += v_f32_mov_group_b((X0), 0xffffffff, grps_, (X0));                                   \
        (X1) += v_f32_mov_group_b((X1), 0xffffffff, grps_, (X1));                                   \
        (X2) += v_f32_mov_group_b((X2), 0xffffffff, grps_, (X2));                                   \
        (X3) += v_f32_mov_group_b((X3), 0xffffffff, grps_, (X3));                                   \
        (X0) += v_f32_shuffle_b((X0), c4, 0, (X0));                                                 \
        (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));                                                 \
        (X2) += v_f32_shuffle_b((X2), c4, 0, (X2));                                                 \
        (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));                                                 \
        (X0) += v_f32_shuffle_b((X0), c2, 0, (X0));                                                 \
        (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));                                                 \
        (X2) += v_f32_shuffle_b((X2), c2, 0, (X2));                                                 \
        (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));                                                 \
        (X0) += v_f32_shuffle_b((X0), c1, 0, (X0));                                                 \
        (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));                                                 \
        (X2) += v_f32_shuffle_b((X2), c1, 0, (X2));                                                 \
        (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));                                                 \
    } while (0)

#define GNS_SIG4_BF16(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const bfloat128 z_ = (bfloat128)(bf16)0.0f;                                                \
        const bfloat128 mn_ = (bfloat128)(bf16)(-86.0f);                                           \
        const bfloat128 l2e_ = (bfloat128)(bf16)1.44269504f;                                       \
        const bfloat128 c2_ = (bfloat128)(bf16)0.24022651f;                                        \
        const bfloat128 c1_ = (bfloat128)(bf16)0.69314718f;                                        \
        const bfloat128 one_ = (bfloat128)(bf16)1.0f;                                              \
        const bfloat128 rc3_ = (bfloat128)(bf16)(-0.2250f);                                        \
        const bfloat128 rc2_ = (bfloat128)(bf16)0.6750f;                                           \
        const bfloat128 rc1_ = (bfloat128)(bf16)(-0.9500f);                                        \
        const bfloat128 xc0_ = v_bf16_max_b(z_ - v_bf16_abs_b((X0)), mn_);                         \
        const bfloat128 xc1_ = v_bf16_max_b(z_ - v_bf16_abs_b((X1)), mn_);                         \
        const bfloat128 xc2_ = v_bf16_max_b(z_ - v_bf16_abs_b((X2)), mn_);                         \
        const bfloat128 xc3_ = v_bf16_max_b(z_ - v_bf16_abs_b((X3)), mn_);                         \
        const bfloat128 t0_ = xc0_ * l2e_, t1_ = xc1_ * l2e_;                                      \
        const bfloat128 t2_ = xc2_ * l2e_, t3_ = xc3_ * l2e_;                                      \
        const short128 n0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                                \
        const short128 n1_ = v_convert_bf16_to_i16_b(t1_, SW_RHNE);                                \
        const short128 n2_ = v_convert_bf16_to_i16_b(t2_, SW_RHNE);                                \
        const short128 n3_ = v_convert_bf16_to_i16_b(t3_, SW_RHNE);                                \
        const bfloat128 f0_ = t0_ - v_convert_i16_to_bf16_b(n0_, 0);                               \
        const bfloat128 f1_ = t1_ - v_convert_i16_to_bf16_b(n1_, 0);                               \
        const bfloat128 f2_ = t2_ - v_convert_i16_to_bf16_b(n2_, 0);                               \
        const bfloat128 f3_ = t3_ - v_convert_i16_to_bf16_b(n3_, 0);                               \
        bfloat128 p0_ = v_bf16_mac_b(c2_, f0_, c1_), p1_ = v_bf16_mac_b(c2_, f1_, c1_);            \
        bfloat128 p2_ = v_bf16_mac_b(c2_, f2_, c1_), p3_ = v_bf16_mac_b(c2_, f3_, c1_);            \
        p0_ = v_bf16_mac_b(p0_, f0_, one_); p1_ = v_bf16_mac_b(p1_, f1_, one_);                    \
        p2_ = v_bf16_mac_b(p2_, f2_, one_); p3_ = v_bf16_mac_b(p3_, f3_, one_);                    \
        const short128 eb0_ = (n0_ + (short128)127) << 7, eb1_ = (n1_ + (short128)127) << 7;       \
        const short128 eb2_ = (n2_ + (short128)127) << 7, eb3_ = (n3_ + (short128)127) << 7;       \
        const bfloat128 e0_ = p0_ * (*((bfloat128*)&eb0_)), e1_ = p1_ * (*((bfloat128*)&eb1_));    \
        const bfloat128 e2_ = p2_ * (*((bfloat128*)&eb2_)), e3_ = p3_ * (*((bfloat128*)&eb3_));    \
        bfloat128 r0_ = v_bf16_mac_b(rc3_, e0_, rc2_), r1_ = v_bf16_mac_b(rc3_, e1_, rc2_);        \
        bfloat128 r2_ = v_bf16_mac_b(rc3_, e2_, rc2_), r3_ = v_bf16_mac_b(rc3_, e3_, rc2_);        \
        r0_ = v_bf16_mac_b(r0_, e0_, rc1_); r1_ = v_bf16_mac_b(r1_, e1_, rc1_);                    \
        r2_ = v_bf16_mac_b(r2_, e2_, rc1_); r3_ = v_bf16_mac_b(r3_, e3_, rc1_);                    \
        r0_ = v_bf16_mac_b(r0_, e0_, one_); r1_ = v_bf16_mac_b(r1_, e1_, one_);                    \
        r2_ = v_bf16_mac_b(r2_, e2_, one_); r3_ = v_bf16_mac_b(r3_, e3_, one_);                    \
        (O0) = v_bf16_sel_less_bf16_b((X0), z_, e0_ * r0_, r0_);                                   \
        (O1) = v_bf16_sel_less_bf16_b((X1), z_, e1_ * r1_, r1_);                                   \
        (O2) = v_bf16_sel_less_bf16_b((X2), z_, e2_ * r2_, r2_);                                   \
        (O3) = v_bf16_sel_less_bf16_b((X3), z_, e3_ * r3_, r3_);                                   \
    } while (0)

#define GNS_EMIT4(X0, X1, X2, X3, Z0, Z1, Z2, Z3, H_BASE, T_IDX) do {                              \
        float128 s0_ = {0}, s1_ = {0}, s2_ = {0}, s3_ = {0};                                       \
        s0_ = v_bf16_mac_acc32_b((X0), (X0), s0_, 0);                                              \
        s1_ = v_bf16_mac_acc32_b((X1), (X1), s1_, 0);                                              \
        s2_ = v_bf16_mac_acc32_b((X2), (X2), s2_, 0);                                              \
        s3_ = v_bf16_mac_acc32_b((X3), (X3), s3_, 0);                                              \
        float64 q0_ = s0_.v1 + s0_.v2, q1_ = s1_.v1 + s1_.v2;                                      \
        float64 q2_ = s2_.v1 + s2_.v2, q3_ = s3_.v1 + s3_.v2;                                      \
        GNS_SUM64_4(q0_, q1_, q2_, q3_);                                                           \
        q0_ = v_f32_mac_b(q0_, (float64)(1.0f / 128.0f), (float64)eps);                            \
        q1_ = v_f32_mac_b(q1_, (float64)(1.0f / 128.0f), (float64)eps);                            \
        q2_ = v_f32_mac_b(q2_, (float64)(1.0f / 128.0f), (float64)eps);                            \
        q3_ = v_f32_mac_b(q3_, (float64)(1.0f / 128.0f), (float64)eps);                            \
        float64 i0_ = as_float64((int64)0x5f3759df - (as_int64(q0_) >> 1));                        \
        float64 i1_ = as_float64((int64)0x5f3759df - (as_int64(q1_) >> 1));                        \
        float64 i2_ = as_float64((int64)0x5f3759df - (as_int64(q2_) >> 1));                        \
        float64 i3_ = as_float64((int64)0x5f3759df - (as_int64(q3_) >> 1));                        \
        const float64 hq0_ = 0.5f * q0_, hq1_ = 0.5f * q1_, hq2_ = 0.5f * q2_, hq3_ = 0.5f * q3_;  \
        i0_ = i0_ * (1.5f - hq0_ * i0_ * i0_); i1_ = i1_ * (1.5f - hq1_ * i1_ * i1_);              \
        i2_ = i2_ * (1.5f - hq2_ * i2_ * i2_); i3_ = i3_ * (1.5f - hq3_ * i3_ * i3_);              \
        i0_ = i0_ * (1.5f - hq0_ * i0_ * i0_); i1_ = i1_ * (1.5f - hq1_ * i1_ * i1_);              \
        i2_ = i2_ * (1.5f - hq2_ * i2_ * i2_); i3_ = i3_ * (1.5f - hq3_ * i3_ * i3_);              \
        const float64_pair_t ip0_ = {i0_, i0_}, ip1_ = {i1_, i1_};                                 \
        const float64_pair_t ip2_ = {i2_, i2_}, ip3_ = {i3_, i3_};                                 \
        const bfloat128 nb0_ = ((X0) * v_convert_f32_to_bf16_all_b(ip0_)) * wb;                    \
        const bfloat128 nb1_ = ((X1) * v_convert_f32_to_bf16_all_b(ip1_)) * wb;                    \
        const bfloat128 nb2_ = ((X2) * v_convert_f32_to_bf16_all_b(ip2_)) * wb;                    \
        const bfloat128 nb3_ = ((X3) * v_convert_f32_to_bf16_all_b(ip3_)) * wb;                    \
        bfloat128 sg0_, sg1_, sg2_, sg3_;                                                          \
        GNS_SIG4_BF16((Z0), (Z1), (Z2), (Z3), sg0_, sg1_, sg2_, sg3_);                             \
        int5 oc0_ = {(H_BASE) << 7, (T_IDX), 0, 0, 0}, oc1_ = {((H_BASE) + 1) << 7, (T_IDX), 0, 0, 0}; \
        int5 oc2_ = {((H_BASE) + 2) << 7, (T_IDX), 0, 0, 0}, oc3_ = {((H_BASE) + 3) << 7, (T_IDX), 0, 0, 0}; \
        v_bf16_st_tnsr(oc0_, out, nb0_ * sg0_);                                                    \
        v_bf16_st_tnsr(oc1_, out, nb1_ * sg1_);                                                    \
        v_bf16_st_tnsr(oc2_, out, nb2_ * sg2_);                                                    \
        v_bf16_st_tnsr(oc3_, out, nb3_ * sg3_);                                                    \
    } while (0)

void main(tensor core, tensor z, tensor w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, w);

    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    const int h0 = start[0], h1 = end[0];
    const int n4 = (h1 - h0) >> 2;
    for (int t = start[1]; t < end[1]; ++t) {
        if (n4 > 0) {
            int hb = h0;
            int5 cc0 = {0, hb, t, 0, 0}, cc1 = {0, hb + 1, t, 0, 0};
            int5 cc2 = {0, hb + 2, t, 0, 0}, cc3 = {0, hb + 3, t, 0, 0};
            int5 zc0 = {hb << 7, t, 0, 0, 0}, zc1 = {(hb + 1) << 7, t, 0, 0, 0};
            int5 zc2 = {(hb + 2) << 7, t, 0, 0, 0}, zc3 = {(hb + 3) << 7, t, 0, 0, 0};
            bfloat128 x0 = v_bf16_ld_tnsr_b(cc0, core, SW_L0CS), x1 = v_bf16_ld_tnsr_b(cc1, core, SW_L0CS);
            bfloat128 x2 = v_bf16_ld_tnsr_b(cc2, core, SW_L0CS), x3 = v_bf16_ld_tnsr_b(cc3, core, SW_L0CS);
            bfloat128 z0 = v_bf16_ld_tnsr_b(zc0, z, SW_L0CS),    z1 = v_bf16_ld_tnsr_b(zc1, z, SW_L0CS);
            bfloat128 z2 = v_bf16_ld_tnsr_b(zc2, z, SW_L0CS),    z3 = v_bf16_ld_tnsr_b(zc3, z, SW_L0CS);
            #pragma loop_unroll(1)
            for (int k = 0; k < n4 - 1; ++k) {
                const int nh = hb + 4;
                cc0[1] = nh; cc1[1] = nh + 1; cc2[1] = nh + 2; cc3[1] = nh + 3;
                zc0[0] = nh << 7; zc1[0] = (nh + 1) << 7; zc2[0] = (nh + 2) << 7; zc3[0] = (nh + 3) << 7;
                const bfloat128 nx0 = v_bf16_ld_tnsr_b(cc0, core, SW_L0CS), nx1 = v_bf16_ld_tnsr_b(cc1, core, SW_L0CS);
                const bfloat128 nx2 = v_bf16_ld_tnsr_b(cc2, core, SW_L0CS), nx3 = v_bf16_ld_tnsr_b(cc3, core, SW_L0CS);
                const bfloat128 nz0 = v_bf16_ld_tnsr_b(zc0, z, SW_L0CS),    nz1 = v_bf16_ld_tnsr_b(zc1, z, SW_L0CS);
                const bfloat128 nz2 = v_bf16_ld_tnsr_b(zc2, z, SW_L0CS),    nz3 = v_bf16_ld_tnsr_b(zc3, z, SW_L0CS);
                GNS_EMIT4(x0, x1, x2, x3, z0, z1, z2, z3, hb, t);
                x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
                z0 = nz0; z1 = nz1; z2 = nz2; z3 = nz3;
                hb = nh;
            }
            GNS_EMIT4(x0, x1, x2, x3, z0, z1, z2, z3, hb, t);
        }
        for (int h = h0 + (n4 << 2); h < h1; ++h) {
            int5 cc = {0, h, t, 0, 0};
            int5 zc = {h << 7, t, 0, 0, 0};
            const float128 xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, core));
            const float128 zf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, z));
            const float64 ss = row_sum(v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2));
            const float64 inv = positive_rsqrt(ss * (1.0f / 128.0f) + eps);
            float64_pair_t n_f;
            n_f.v1 = xf.v1 * inv; n_f.v2 = xf.v2 * inv;
            const bfloat128 nb = wb * v_convert_f32_to_bf16_all_b(n_f);
            const float128 nbf = v_convert_bf16_to_f32_all_b(nb);
            float64_pair_t out_f;
            out_f.v1 = nbf.v1 * ink_sigmoid(zf.v1);
            out_f.v2 = nbf.v2 * ink_sigmoid(zf.v2);
            v_bf16_st_tnsr(zc, out, v_convert_f32_to_bf16_all_b(out_f));
        }
    }
}
