// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Verify16 Hybrid Heavy-MME Zero-Spill SwiGLU + Row-Quant F8 (0 spills, native BF16 4-way sigmoid!).
// Tensors (dim 0 fastest):
//   hm_c_gu bf16 [1280, 16, 16]
//   hm_xsc  f32  [64, 16, 16]
//   h_exp   i32  [16]
//   h_cnt   i32  [16]
//   w13_g   f32  [2, 512]
//   hm_a_dn f8   [640, 16, 16]
//   hm_asc  f32  [64, 16, 16]
// Index space: [h_max] (1 TPC per heavy expert slot h). Params: none.
#include "ink_math_gaudi2.h"

#define HSW_SIG4_BF16(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const bfloat128 z_   = (bfloat128)(bf16)0.0f;                                              \
        const bfloat128 mn_  = (bfloat128)(bf16)(-86.0f);                                          \
        const bfloat128 l2e_ = (bfloat128)(bf16)1.44269504f;                                       \
        const bfloat128 c2_  = (bfloat128)(bf16)0.24022651f;                                       \
        const bfloat128 c1_  = (bfloat128)(bf16)0.69314718f;                                       \
        const bfloat128 one_ = (bfloat128)(bf16)1.0f;                                              \
        const bfloat128 rc3_ = (bfloat128)(bf16)(-0.2250f);                                        \
        const bfloat128 rc2_ = (bfloat128)(bf16)0.6750f;                                           \
        const bfloat128 rc1_ = (bfloat128)(bf16)(-0.9500f);                                        \
        const bfloat128 xc0_ = v_bf16_max_b(z_ - v_bf16_abs_b((X0)), mn_);                         \
        const bfloat128 xc1_ = v_bf16_max_b(z_ - v_bf16_abs_b((X1)), mn_);                         \
        const bfloat128 xc2_ = v_bf16_max_b(z_ - v_bf16_abs_b((X2)), mn_);                         \
        const bfloat128 xc3_ = v_bf16_max_b(z_ - v_bf16_abs_b((X3)), mn_);                         \
        const bfloat128 t0_  = xc0_ * l2e_, t1_ = xc1_ * l2e_;                                     \
        const bfloat128 t2_  = xc2_ * l2e_, t3_ = xc3_ * l2e_;                                     \
        const short128  n0_  = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                              \
        const short128  n1_  = v_convert_bf16_to_i16_b(t1_, SW_RHNE);                              \
        const short128  n2_  = v_convert_bf16_to_i16_b(t2_, SW_RHNE);                              \
        const short128  n3_  = v_convert_bf16_to_i16_b(t3_, SW_RHNE);                              \
        const bfloat128 f0_  = t0_ - v_convert_i16_to_bf16_b(n0_, 0);                              \
        const bfloat128 f1_  = t1_ - v_convert_i16_to_bf16_b(n1_, 0);                              \
        const bfloat128 f2_  = t2_ - v_convert_i16_to_bf16_b(n2_, 0);                              \
        const bfloat128 f3_  = t3_ - v_convert_i16_to_bf16_b(n3_, 0);                              \
        bfloat128 p0_ = v_bf16_mac_b(c2_, f0_, c1_), p1_ = v_bf16_mac_b(c2_, f1_, c1_);            \
        bfloat128 p2_ = v_bf16_mac_b(c2_, f2_, c1_), p3_ = v_bf16_mac_b(c2_, f3_, c1_);            \
        p0_ = v_bf16_mac_b(p0_, f0_, one_); p1_ = v_bf16_mac_b(p1_, f1_, one_);                    \
        p2_ = v_bf16_mac_b(p2_, f2_, one_); p3_ = v_bf16_mac_b(p3_, f3_, one_);                    \
        const short128  eb0_ = (n0_ + (short128)127) << 7, eb1_ = (n1_ + (short128)127) << 7;      \
        const short128  eb2_ = (n2_ + (short128)127) << 7, eb3_ = (n3_ + (short128)127) << 7;      \
        const bfloat128 e0_  = p0_ * (*((bfloat128*)&eb0_)), e1_ = p1_ * (*((bfloat128*)&eb1_));   \
        const bfloat128 e2_  = p2_ * (*((bfloat128*)&eb2_)), e3_ = p3_ * (*((bfloat128*)&eb3_));   \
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

#define HSW_SIG1_BF16(X0, O0) do {                                                                 \
        const bfloat128 z_   = (bfloat128)(bf16)0.0f;                                              \
        const bfloat128 mn_  = (bfloat128)(bf16)(-86.0f);                                          \
        const bfloat128 l2e_ = (bfloat128)(bf16)1.44269504f;                                       \
        const bfloat128 c2_  = (bfloat128)(bf16)0.24022651f;                                       \
        const bfloat128 c1_  = (bfloat128)(bf16)0.69314718f;                                       \
        const bfloat128 one_ = (bfloat128)(bf16)1.0f;                                              \
        const bfloat128 rc3_ = (bfloat128)(bf16)(-0.2250f);                                        \
        const bfloat128 rc2_ = (bfloat128)(bf16)0.6750f;                                           \
        const bfloat128 rc1_ = (bfloat128)(bf16)(-0.9500f);                                        \
        const bfloat128 xc0_ = v_bf16_max_b(z_ - v_bf16_abs_b((X0)), mn_);                         \
        const bfloat128 t0_  = xc0_ * l2e_;                                                        \
        const short128  n0_  = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                              \
        const bfloat128 f0_  = t0_ - v_convert_i16_to_bf16_b(n0_, 0);                              \
        bfloat128 p0_ = v_bf16_mac_b(c2_, f0_, c1_);                                               \
        p0_ = v_bf16_mac_b(p0_, f0_, one_);                                                        \
        const short128  eb0_ = (n0_ + (short128)127) << 7;                                         \
        const bfloat128 e0_  = p0_ * (*((bfloat128*)&eb0_));                                       \
        bfloat128 r0_ = v_bf16_mac_b(rc3_, e0_, rc2_);                                             \
        r0_ = v_bf16_mac_b(r0_, e0_, rc1_);                                                        \
        r0_ = v_bf16_mac_b(r0_, e0_, one_);                                                        \
        (O0) = v_bf16_sel_less_bf16_b((X0), z_, e0_ * r0_, r0_);                                   \
    } while (0)

static inline float64 hsw_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 hsw_interl_pair_to_f8_256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp2 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    const uint64 u1 = *((uint64*)&sp0) >> 16;
    const uint64 u3 = *((uint64*)&sp2) >> 16;
    const minifloat256 sp1 = *((minifloat256*)&u1);
    const minifloat256 sp3 = *((minifloat256*)&u3);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    minifloat256 p2 = v_f8_pack_b(sp2, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    minifloat256 p3 = v_f8_pack_b(sp3, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_4, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_4, p1);
    p2 = v_f8_pack_b(sp2, SW_GROUP_1 | SW_STRIDE_4, p2);
    p3 = v_f8_pack_b(sp3, SW_GROUP_1 | SW_STRIDE_4, p3);
    minifloat256 v0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK41, (minifloat256)0);
    const minifloat256 v1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK41, (minifloat256)0);
    const minifloat256 v2 = v_f8_mov_dual_group_pack_b(p2, SW_PACK41, (minifloat256)0);
    const minifloat256 v3 = v_f8_mov_dual_group_pack_b(p3, SW_PACK41, (minifloat256)0);
    v0 = v_f8_mov_dual_group_b(v1, 0xffffffff, 0, 1, MkWr(1, 1), v0);
    v0 = v_f8_mov_dual_group_b(v2, 0xffffffff, 0, 2, MkWr(1, 1), v0);
    v0 = v_f8_mov_dual_group_b(v3, 0xffffffff, 0, 3, MkWr(1, 1), v0);
    return v0;
}

static inline minifloat256 hsw_interl_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const uint64 u1 = *((uint64*)&sp0) >> 16;
    const minifloat256 sp1 = *((minifloat256*)&u1);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_4, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_4, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_4, p1);
    minifloat256 v0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK41, (minifloat256)0);
    const minifloat256 v1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK41, (minifloat256)0);
    return v_f8_mov_dual_group_b(v1, 0xffffffff, 0, 1, MkWr(1, 1), v0);
}

void main(tensor hm_c_gu, tensor hm_xsc, tensor h_exp, tensor h_cnt, tensor w13_g, tensor hm_a_dn, tensor hm_asc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int HMAX   = get_dim_size(h_exp, 0);

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);

    // Load-balanced across 24 TPCs at 2-row pair granularity (2 * 640 B = 1280 B = 5 * 256 B -> 0 SRAM RMW races!)
    for (int tid = start[0]; tid < end[0]; ++tid) {
        int rem = tid;
        #pragma loop_unroll(1)
        for (int h = 0; h < HMAX; ++h) {
            int5 hc = {h, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(hc, h_exp));
            if (e < 0) break;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(hc, h_cnt));
            const int np = (cnt + 1) >> 1;
            if (rem >= np) {
                rem -= np;
                continue;
            }

            int5 gc0 = {0, e, 0, 0, 0}, gc1 = {1, e, 0, 0, 0};
            const float sg_e = s_f32_ld_g((__global__ float*)gen_addr(gc0, w13_g)) * 0.03125f;
            const float su_e = s_f32_ld_g((__global__ float*)gen_addr(gc1, w13_g)) * 0.03125f;

            #pragma loop_unroll(1)
            for (; rem < np; rem += 24) {
                const int m0 = rem << 1;
                const int m_end = (m0 + 2 <= cnt) ? (m0 + 2) : cnt;
                #pragma loop_unroll(1)
                for (int m = m0; m < m_end; ++m) {
                    int5 sc_c = {0, m, h, 0, 0};
                    const float xsc = s_f32_ld_g((__global__ float*)gen_addr(sc_c, hm_xsc));
                    const float64 sg = (float64)(sg_e * xsc), su = (float64)(su_e * xsc);

                    int5 c0 = {0, m, h, 0, 0}, c1c = {128, m, h, 0, 0}, c2c = {256, m, h, 0, 0}, c3c = {384, m, h, 0, 0};
                    bfloat128 ga0, ua0, ga1, ua1, ga2, ua2, ga3, ua3;
                    {
                        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  hm_c_gu));
                        const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, hm_c_gu));
                        const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, hm_c_gu));
                        const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3c, hm_c_gu));
                        const float64_pair_t gp0 = {p0.v1 * sg, p1.v1 * sg}, up0 = {p0.v2 * su, p1.v2 * su};
                        const float64_pair_t gp1 = {p2.v1 * sg, p3.v1 * sg}, up1 = {p2.v2 * su, p3.v2 * su};
                        ga0 = v_convert_f32_to_bf16_all_b(gp0); ua0 = v_convert_f32_to_bf16_all_b(up0);
                        ga1 = v_convert_f32_to_bf16_all_b(gp1); ua1 = v_convert_f32_to_bf16_all_b(up1);
                    }
                    c0[0] = 512; c1c[0] = 640; c2c[0] = 768; c3c[0] = 896;
                    {
                        const float64_pair_t p4 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  hm_c_gu));
                        const float64_pair_t p5 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, hm_c_gu));
                        const float64_pair_t p6 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, hm_c_gu));
                        const float64_pair_t p7 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3c, hm_c_gu));
                        const float64_pair_t gp2 = {p4.v1 * sg, p5.v1 * sg}, up2 = {p4.v2 * su, p5.v2 * su};
                        const float64_pair_t gp3 = {p6.v1 * sg, p7.v1 * sg}, up3 = {p6.v2 * su, p7.v2 * su};
                        ga2 = v_convert_f32_to_bf16_all_b(gp2); ua2 = v_convert_f32_to_bf16_all_b(up2);
                        ga3 = v_convert_f32_to_bf16_all_b(gp3); ua3 = v_convert_f32_to_bf16_all_b(up3);
                    }
                    bfloat128 sa0, sa1, sa2, sa3;
                    HSW_SIG4_BF16(ga0, ga1, ga2, ga3, sa0, sa1, sa2, sa3);
                    const bfloat128 a0 = (ga0 * sa0) * ua0, a1 = (ga1 * sa1) * ua1;
                    const bfloat128 a2 = (ga2 * sa2) * ua2, a3 = (ga3 * sa3) * ua3;

                    c0[0] = 1024; c1c[0] = 1152;
                    const float64_pair_t p8 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  hm_c_gu));
                    const float64_pair_t p9 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, hm_c_gu));
                    const float64_pair_t gp4 = {p8.v1 * sg, p9.v1 * sg}, up4 = {p8.v2 * su, p9.v2 * su};
                    const bfloat128 ga4 = v_convert_f32_to_bf16_all_b(gp4), ua4 = v_convert_f32_to_bf16_all_b(up4);
                    bfloat128 sa4;
                    HSW_SIG1_BF16(ga4, sa4);
                    const bfloat128 a4 = (ga4 * sa4) * ua4;

                    bfloat128 mx = v_bf16_max_b(v_bf16_abs_b(a0), v_bf16_abs_b(a1));
                    mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(a2), v_bf16_abs_b(a3)));
                    mx = v_bf16_max_b(mx, v_bf16_abs_b(a4));
                    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
                    const float64 m64 = hsw_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
                    const float64 asc = (m64 + 1e-8f) * (1.0f / 240.0f);
                    float64 ainv = as_float64((int64)0x7ef311c3 - as_int64(asc));
                    ainv = ainv * (2.0f - asc * ainv);
                    ainv = ainv * (2.0f - asc * ainv);
                    ainv = ainv * (2.0f - asc * ainv);
                    const float64_pair_t ip = {ainv, ainv};
                    const bfloat128 inv = v_convert_f32_to_bf16_all_b(ip);

                    v_f32_st_tnsr(sc_c, hm_asc, asc);
                    int5 oa0 = {0, m, h, 0, 0}, oa1 = {256, m, h, 0, 0}, oa2 = {512, m, h, 0, 0};
                    v_f8_st_tnsr(oa0, hm_a_dn, hsw_interl_pair_to_f8_256(a0 * inv, a1 * inv));
                    v_f8_st_tnsr(oa1, hm_a_dn, hsw_interl_pair_to_f8_256(a2 * inv, a3 * inv));
                    v_f8_st_tnsr_partial(oa2, hm_a_dn, hsw_interl_to_f8_lo128(a4 * inv), 127, 0);
                }
            }
            rem -= np;
        }
    }
}
