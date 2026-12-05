// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill FP8 Zero-Spill 2-Row Interleaved SwiGLU + Row-Quant F8 using 10-op Shuffle-LUT BF16 Sigmoid!
// Issues 8 loads in flight across (ra, rb) per 256-col chunk, converts immediately -> 0 spills + full HBM MLP!
// Tensors (dim 0 fastest):
//   gu       bf16 [1280, R_flat]
//   cnt      i32  [E=512]
//   w13_g    f32  [2, E=512]
//   exp_base i32  [E+1=513]
//   xq_scale f32  [1, R_flat]
//   aq       f8   [640, R_flat]
//   aq_scale f32  [1, R_flat]
// Index space: [24]. Params: none.
#include "ink_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 swb_a[4];
__local__ bfloat128 swb_b[4];
__local__ uchar256  swb_shuf[3];

#define SWB_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define SWB_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, SWB_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, SWB_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, SWB_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, SWB_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                   \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                   \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                            \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                            \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                            \
    } while (0)

static inline float64 max64_swb(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, SWB_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, SWB_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 bf16_interl_pair_to_f8_256(bfloat128 a, bfloat128 b) {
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

static inline minifloat256 bf16_interl_to_f8_lo128(bfloat128 a) {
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

#define SWB_CHUNK256_2(COL, RA, RB, SGA, SUA, SGB, SUB, K_OFF, MXA, MXB) do {                      \
        int5 __a0 = {(COL), (RA), 0, 0, 0}, __a1 = {(COL) + 128, (RA), 0, 0, 0};                   \
        int5 __a2 = {(COL) + 256, (RA), 0, 0, 0}, __a3 = {(COL) + 384, (RA), 0, 0, 0};             \
        int5 __b0 = {(COL), (RB), 0, 0, 0}, __b1 = {(COL) + 128, (RB), 0, 0, 0};                   \
        int5 __b2 = {(COL) + 256, (RB), 0, 0, 0}, __b3 = {(COL) + 384, (RB), 0, 0, 0};             \
        const bfloat128 __la0 = v_bf16_ld_tnsr_b(__a0, gu, SW_L0CS), __la1 = v_bf16_ld_tnsr_b(__a1, gu, SW_L0CS); \
        const bfloat128 __la2 = v_bf16_ld_tnsr_b(__a2, gu, SW_L0CS), __la3 = v_bf16_ld_tnsr_b(__a3, gu, SW_L0CS); \
        const bfloat128 __lb0 = v_bf16_ld_tnsr_b(__b0, gu, SW_L0CS), __lb1 = v_bf16_ld_tnsr_b(__b1, gu, SW_L0CS); \
        const bfloat128 __lb2 = v_bf16_ld_tnsr_b(__b2, gu, SW_L0CS), __lb3 = v_bf16_ld_tnsr_b(__b3, gu, SW_L0CS); \
        bfloat128 __ga0, __ua0, __ga1, __ua1, __gb0, __ub0, __gb1, __ub1;                          \
        {                                                                                          \
            const float64_pair_t __p0 = v_convert_bf16_to_f32_all_b(__la0);                        \
            const float64_pair_t __p1 = v_convert_bf16_to_f32_all_b(__la1);                        \
            const float64_pair_t __gp = {__p0.v1 * (SGA), __p1.v1 * (SGA)};                        \
            const float64_pair_t __up = {__p0.v2 * (SUA), __p1.v2 * (SUA)};                        \
            __ga0 = v_convert_f32_to_bf16_all_b(__gp); __ua0 = v_convert_f32_to_bf16_all_b(__up);  \
        }                                                                                          \
        {                                                                                          \
            const float64_pair_t __p2 = v_convert_bf16_to_f32_all_b(__la2);                        \
            const float64_pair_t __p3 = v_convert_bf16_to_f32_all_b(__la3);                        \
            const float64_pair_t __gp = {__p2.v1 * (SGA), __p3.v1 * (SGA)};                        \
            const float64_pair_t __up = {__p2.v2 * (SUA), __p3.v2 * (SUA)};                        \
            __ga1 = v_convert_f32_to_bf16_all_b(__gp); __ua1 = v_convert_f32_to_bf16_all_b(__up);  \
        }                                                                                          \
        {                                                                                          \
            const float64_pair_t __p0 = v_convert_bf16_to_f32_all_b(__lb0);                        \
            const float64_pair_t __p1 = v_convert_bf16_to_f32_all_b(__lb1);                        \
            const float64_pair_t __gp = {__p0.v1 * (SGB), __p1.v1 * (SGB)};                        \
            const float64_pair_t __up = {__p0.v2 * (SUB), __p1.v2 * (SUB)};                        \
            __gb0 = v_convert_f32_to_bf16_all_b(__gp); __ub0 = v_convert_f32_to_bf16_all_b(__up);  \
        }                                                                                          \
        {                                                                                          \
            const float64_pair_t __p2 = v_convert_bf16_to_f32_all_b(__lb2);                        \
            const float64_pair_t __p3 = v_convert_bf16_to_f32_all_b(__lb3);                        \
            const float64_pair_t __gp = {__p2.v1 * (SGB), __p3.v1 * (SGB)};                        \
            const float64_pair_t __up = {__p2.v2 * (SUB), __p3.v2 * (SUB)};                        \
            __gb1 = v_convert_f32_to_bf16_all_b(__gp); __ub1 = v_convert_f32_to_bf16_all_b(__up);  \
        }                                                                                          \
        bfloat128 __sa0, __sa1, __sb0, __sb1;                                                      \
        BF16_SIG4_LUT(__ga0, __ga1, __gb0, __gb1, tab0, tab1, __sa0, __sa1, __sb0, __sb1);         \
        const bfloat128 __o0 = (__ga0 * __sa0) * __ua0, __o1 = (__ga1 * __sa1) * __ua1;            \
        const bfloat128 __o2 = (__gb0 * __sb0) * __ub0, __o3 = (__gb1 * __sb1) * __ub1;            \
        swb_a[(K_OFF) + 0] = __o0; swb_a[(K_OFF) + 1] = __o1;                                      \
        swb_b[(K_OFF) + 0] = __o2; swb_b[(K_OFF) + 1] = __o3;                                      \
        (MXA) = v_bf16_max_b((MXA), v_bf16_max_b(v_bf16_abs_b(__o0), v_bf16_abs_b(__o1)));         \
        (MXB) = v_bf16_max_b((MXB), v_bf16_max_b(v_bf16_abs_b(__o2), v_bf16_abs_b(__o3)));         \
    } while (0)

void main(tensor gu, tensor cnt, tensor w13_g, tensor exp_base, tensor xq_scale, tensor aq, tensor aq_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(w13_g, 1);
    int5 rtc = {E, 0, 0, 0, 0};
    const int R_tot = s_i32_ld_g((__global__ int*)gen_addr(rtc, exp_base));
    if (R_tot <= 0) return;
    const int per = (((R_tot + 23) / 24) + 63) & ~63;

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    swb_shuf[0] = *((uchar256*)&c4u);
    swb_shuf[1] = *((uchar256*)&c2u);
    swb_shuf[2] = *((uchar256*)&c1u);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > R_tot) r1 = R_tot;
        if (r0 >= r1) continue;

        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            int5 mc = {mid, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(mc, exp_base)) <= r0) lo = mid;
            else hi = mid;
        }
        int e = lo;
        int5 ec = {e, 0, 0, 0, 0};
        int e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
        ec[0] = e + 1;
        int e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int5 gc = {0, e, 0, 0, 0};
        float sg_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
        gc[0] = 1;
        float su_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;

        int r = r0;
        #pragma loop_unroll(1)
        for (; r < r1; ) {
            if (r >= e_next) {
                while (e + 1 < E) {
                    ++e;
                    ec[0] = e + 1;
                    e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                    if (r < e_next) break;
                }
                ec[0] = e;
                e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
                gc[0] = 0; gc[1] = e;
                sg_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
                gc[0] = 1;
                su_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
            }
            if (r >= e_valid_end) {
                const minifloat256 z256 = (minifloat256)0;
                const int p_end = (e_next < r1) ? e_next : r1;
                #pragma loop_unroll(1)
                for (; r < p_end; ++r) {
                    int5 oc0 = {0, r, 0, 0, 0}, oc1 = {256, r, 0, 0, 0}, oc2 = {512, r, 0, 0, 0};
                    v_f8_st_tnsr(oc0, aq, z256);
                    v_f8_st_tnsr(oc1, aq, z256);
                    v_f8_st_tnsr_partial(oc2, aq, z256, 127, 0);
                    v_f32_st_tnsr(oc0, aq_scale, (float64)0.0f);
                }
                continue;
            }

            const int v_end = (e_valid_end < r1) ? e_valid_end : r1;
            #pragma loop_unroll(1)
            for (; r + 1 < v_end; r += 2) {
                const int ra = r, rb = r + 1;
                int5 rca = {0, ra, 0, 0, 0}, rcb = {0, rb, 0, 0, 0};
                const float xsca = s_f32_ld_g((__global__ float*)gen_addr(rca, xq_scale));
                const float xscb = s_f32_ld_g((__global__ float*)gen_addr(rcb, xq_scale));
                const float sga = sg_e * xsca, sua = su_e * xsca;
                const float sgb = sg_e * xscb, sub = su_e * xscb;

                bfloat128 mxa = (bfloat128)0, mxb = (bfloat128)0;
                SWB_CHUNK256_2(0,   ra, rb, sga, sua, sgb, sub, 0, mxa, mxb);
                SWB_CHUNK256_2(512, ra, rb, sga, sua, sgb, sub, 2, mxa, mxb);

                int5 ga0 = {1024, ra, 0, 0, 0}, ga1 = {1152, ra, 0, 0, 0};
                int5 gb0 = {1024, rb, 0, 0, 0}, gb1 = {1152, rb, 0, 0, 0};
                const bfloat128 ba8 = v_bf16_ld_tnsr_b(ga0, gu, SW_L0CS), ba9 = v_bf16_ld_tnsr_b(ga1, gu, SW_L0CS);
                const bfloat128 bb8 = v_bf16_ld_tnsr_b(gb0, gu, SW_L0CS), bb9 = v_bf16_ld_tnsr_b(gb1, gu, SW_L0CS);
                bfloat128 gi4a, ui4a, gi4b, ui4b;
                {
                    const float64_pair_t p8 = v_convert_bf16_to_f32_all_b(ba8), p9 = v_convert_bf16_to_f32_all_b(ba9);
                    const float64_pair_t gp = {p8.v1 * sga, p9.v1 * sga}, up = {p8.v2 * sua, p9.v2 * sua};
                    gi4a = v_convert_f32_to_bf16_all_b(gp); ui4a = v_convert_f32_to_bf16_all_b(up);
                }
                {
                    const float64_pair_t p8 = v_convert_bf16_to_f32_all_b(bb8), p9 = v_convert_bf16_to_f32_all_b(bb9);
                    const float64_pair_t gp = {p8.v1 * sgb, p9.v1 * sgb}, up = {p8.v2 * sub, p9.v2 * sub};
                    gi4b = v_convert_f32_to_bf16_all_b(gp); ui4b = v_convert_f32_to_bf16_all_b(up);
                }
                bfloat128 si4a, si4b;
                BF16_SIG2_LUT(gi4a, gi4b, tab0, tab1, si4a, si4b);
                const bfloat128 a4 = (gi4a * si4a) * ui4a;
                const bfloat128 b4 = (gi4b * si4b) * ui4b;

                mxa = v_bf16_max_b(mxa, v_bf16_abs_b(a4));
                mxb = v_bf16_max_b(mxb, v_bf16_abs_b(b4));
                const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mxa);
                const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mxb);
                float64 mxa64 = v_f32_max_b(mfa.v1, mfa.v2);
                float64 mxb64 = v_f32_max_b(mfb.v1, mfb.v2);
                SWB_MAX64_2(mxa64, mxb64, swb_shuf[0], swb_shuf[1], swb_shuf[2]);

                const float64 asca = (mxa64 + 1e-8f) * (1.0f / 240.0f);
                const float64 ascb = (mxb64 + 1e-8f) * (1.0f / 240.0f);
                float64 ainva = as_float64((int64)0x7ef311c3 - as_int64(asca));
                float64 ainvb = as_float64((int64)0x7ef311c3 - as_int64(ascb));
                ainva = ainva * (2.0f - asca * ainva); ainvb = ainvb * (2.0f - ascb * ainvb);
                ainva = ainva * (2.0f - asca * ainva); ainvb = ainvb * (2.0f - ascb * ainvb);
                ainva = ainva * (2.0f - asca * ainva); ainvb = ainvb * (2.0f - ascb * ainvb);
                const float64_pair_t invpa = {ainva, ainva}, invpb = {ainvb, ainvb};
                const bfloat128 inva = v_convert_f32_to_bf16_all_b(invpa);
                const bfloat128 invb = v_convert_f32_to_bf16_all_b(invpb);
                v_f32_st_tnsr(rca, aq_scale, asca);
                v_f32_st_tnsr(rcb, aq_scale, ascb);

                int5 oa0 = {0, ra, 0, 0, 0}, oa1 = {256, ra, 0, 0, 0}, oa2 = {512, ra, 0, 0, 0};
                int5 ob0 = {0, rb, 0, 0, 0}, ob1 = {256, rb, 0, 0, 0}, ob2 = {512, rb, 0, 0, 0};
                v_f8_st_tnsr(oa0, aq, bf16_interl_pair_to_f8_256(swb_a[0] * inva, swb_a[1] * inva));
                v_f8_st_tnsr(ob0, aq, bf16_interl_pair_to_f8_256(swb_b[0] * invb, swb_b[1] * invb));
                v_f8_st_tnsr(oa1, aq, bf16_interl_pair_to_f8_256(swb_a[2] * inva, swb_a[3] * inva));
                v_f8_st_tnsr(ob1, aq, bf16_interl_pair_to_f8_256(swb_b[2] * invb, swb_b[3] * invb));
                v_f8_st_tnsr_partial(oa2, aq, bf16_interl_to_f8_lo128(a4 * inva), 127, 0);
                v_f8_st_tnsr_partial(ob2, aq, bf16_interl_to_f8_lo128(b4 * invb), 127, 0);
            }
            if (r < v_end) {
                int5 rc = {0, r, 0, 0, 0};
                const float xsc = s_f32_ld_g((__global__ float*)gen_addr(rc, xq_scale));
                const float sgr = sg_e * xsc, sur = su_e * xsc;
                bfloat128 mx = (bfloat128)0;
                for (int k = 0; k < 2; ++k) {
                    const int col = k << 9;
                    int5 c0 = {col, r, 0, 0, 0}, c1 = {col + 128, r, 0, 0, 0}, c2 = {col + 256, r, 0, 0, 0}, c3 = {col + 384, r, 0, 0, 0};
                    const bfloat128 l0 = v_bf16_ld_tnsr_b(c0, gu, SW_L0CS), l1 = v_bf16_ld_tnsr_b(c1, gu, SW_L0CS);
                    const bfloat128 l2 = v_bf16_ld_tnsr_b(c2, gu, SW_L0CS), l3 = v_bf16_ld_tnsr_b(c3, gu, SW_L0CS);
                    bfloat128 g0, u0, g1, u1, s0, s1;
                    {
                        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(l0), p1 = v_convert_bf16_to_f32_all_b(l1);
                        const float64_pair_t gp = {p0.v1 * sgr, p1.v1 * sgr}, up = {p0.v2 * sur, p1.v2 * sur};
                        g0 = v_convert_f32_to_bf16_all_b(gp); u0 = v_convert_f32_to_bf16_all_b(up);
                    }
                    {
                        const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(l2), p3 = v_convert_bf16_to_f32_all_b(l3);
                        const float64_pair_t gp = {p2.v1 * sgr, p3.v1 * sgr}, up = {p2.v2 * sur, p3.v2 * sur};
                        g1 = v_convert_f32_to_bf16_all_b(gp); u1 = v_convert_f32_to_bf16_all_b(up);
                    }
                    BF16_SIG2_LUT(g0, g1, tab0, tab1, s0, s1);
                    const bfloat128 a0 = (g0 * s0) * u0, a1 = (g1 * s1) * u1;
                    swb_a[k * 2 + 0] = a0; swb_a[k * 2 + 1] = a1;
                    mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(a0), v_bf16_abs_b(a1)));
                }
                int5 g0c = {1024, r, 0, 0, 0}, g1c = {1152, r, 0, 0, 0};
                const float64_pair_t p8 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(g0c, gu, SW_L0CS));
                const float64_pair_t p9 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(g1c, gu, SW_L0CS));
                const float64_pair_t gp4 = {p8.v1 * sgr, p9.v1 * sgr}, up4 = {p8.v2 * sur, p9.v2 * sur};
                const bfloat128 gi4 = v_convert_f32_to_bf16_all_b(gp4), ui4 = v_convert_f32_to_bf16_all_b(up4);
                bfloat128 si4;
                BF16_SIG1_LUT(gi4, tab0, tab1, si4);
                const bfloat128 a4 = (gi4 * si4) * ui4;
                mx = v_bf16_max_b(mx, v_bf16_abs_b(a4));
                const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
                const float64 mx64 = max64_swb(v_f32_max_b(mxf.v1, mxf.v2), swb_shuf[0], swb_shuf[1], swb_shuf[2]);
                const float64 asc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
                float64 ainv_v = as_float64((int64)0x7ef311c3 - as_int64(asc_v));
                ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
                ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
                ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
                const float64_pair_t ainvp = {ainv_v, ainv_v};
                const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ainvp);
                v_f32_st_tnsr(rc, aq_scale, asc_v);
                int5 oc0 = {0, r, 0, 0, 0}, oc1 = {256, r, 0, 0, 0}, oc2 = {512, r, 0, 0, 0};
                v_f8_st_tnsr(oc0, aq, bf16_interl_pair_to_f8_256(swb_a[0] * inv_b, swb_a[1] * inv_b));
                v_f8_st_tnsr(oc1, aq, bf16_interl_pair_to_f8_256(swb_a[2] * inv_b, swb_a[3] * inv_b));
                v_f8_st_tnsr_partial(oc2, aq, bf16_interl_to_f8_lo128(a4 * inv_b), 127, 0);
                ++r;
            }
        }
    }
}
