// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Dedicated Ultra-Tiny T=1 Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU + FP8 Quant (V12!).
// 16 TPCs x GS=2 (1 wave, 2 TPCs/expert): ZERO branches, ~10 KiB .text -> 100% L0I resident!
// Writes contiguous 4-byte act_sc {F/128, J, 1} (128 B total = 1 L0D line!) via race-free s_f32_st_tnsr_s.
// Index space: [16] (16 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4MU1_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

volatile __local__ float64 q4mu1_wraw[2];
volatile __local__ float64 q4mu1_vlm[8];

static inline minifloat q4mu1_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4mu1_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4MU1_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4MU1_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4MU1_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4MU1_ALL_DG, wsv);
}

static inline float64 q4mu1_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

static inline float64 q4mu1_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4MU1_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4MU1_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4mu1_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4MU1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                    \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4mu1_b2f8((PV));                                                    \
        const minifloat _x1 = q4mu1_b2f8((PV) >> 8);                                               \
        const minifloat _x2 = q4mu1_b2f8((PV) >> 16);                                              \
        const minifloat _x3 = q4mu1_b2f8((PV) >> 24);                                              \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor u_exp, tensor w13_q, tensor w13_s, tensor act_f8, tensor act_sc)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 16) return;

    const int u    = tid >> 1;
    const int grp  = (tid & 1) << 1;
    const int n0   = grp << 8;
    const int n1   = (grp + 1) << 8;
    const int KB   = get_dim_size(w13_q, 1) >> 7; // 16

    int5 uc = {u, 0, 0, 0, 0};
    const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
    if (e < 0) return;

    int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
    const float64 ws_lo_in = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
    const float64 ws_hi_in = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);

    int5 scc0 = {0, 0, 0, 0, 0};
    const float xs_s = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
    {
        int5 pc = {0, 0, 0, 0, 0};
        #pragma loop_unroll(8)
        for (int pf = 0; pf < 8; ++pf) {
            prefetch((__global__ void*)gen_addr(pc, x_f8));
            pc[0] += 256;
        }
    }

    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
    int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
    uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
    minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
    minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);

    {
        const float64 z = (float64)0.0f;
        #pragma loop_unroll(8)
        for (int i = 0; i < 8; ++i) q4mu1_vlm[i] = z;
    }

    const unsigned int m_g0 = ((unsigned int)((grp << 1) + 0) | 0x80u) * 0x01010101u;
    const unsigned int m_u0 = ((unsigned int)((grp << 1) + 1) | 0x80u) * 0x01010101u;
    const unsigned int m_g1 = ((unsigned int)((grp << 1) + 2) | 0x80u) * 0x01010101u;
    const unsigned int m_u1 = ((unsigned int)((grp << 1) + 3) | 0x80u) * 0x01010101u;

    int5 xc = {0, 0, 0, 0, 0};
    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);

    #pragma loop_unroll(1)
    for (int kb = 0; kb < KB; ++kb) {
        const int last_kb = (kb == KB - 1);
        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
        #pragma loop_unroll(1)
        for (int s = 0; s < 7; ++s) {
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
        }
        if (!last_kb) {
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
        } else {
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
            Q4MU1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
            Q4MU1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
        }
        if (kb == 0) { q4mu1_wraw[0] = ws_lo_in; q4mu1_wraw[1] = ws_hi_in; }
        const float64 r_dg = q4mu1_bcast_dg((kb == 0) ? ws_lo_in : q4mu1_wraw[kb >> 3], (kb & 7) >> 1);
        const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
        const float64 sg0_b = q4mu1_shuf16(r_dg, m_g0 | hi), su0_b = q4mu1_shuf16(r_dg, m_u0 | hi);
        const float64 sg1_b = q4mu1_shuf16(r_dg, m_g1 | hi), su1_b = q4mu1_shuf16(r_dg, m_u1 | hi);
        float64 t0 = q4mu1_vlm[0], t1 = q4mu1_vlm[1], t2 = q4mu1_vlm[2], t3 = q4mu1_vlm[3];
        q4mu1_vlm[0] = v_f32_mac_b(b0.v1 + b1.v1, sg0_b, t0); q4mu1_vlm[1] = v_f32_mac_b(b0.v2 + b1.v2, su0_b, t1);
        q4mu1_vlm[2] = v_f32_mac_b(b0.v3 + b1.v3, sg0_b, t2); q4mu1_vlm[3] = v_f32_mac_b(b0.v4 + b1.v4, su0_b, t3);
        t0 = q4mu1_vlm[4]; t1 = q4mu1_vlm[5]; t2 = q4mu1_vlm[6]; t3 = q4mu1_vlm[7];
        q4mu1_vlm[4] = v_f32_mac_b(c0.v1 + c1.v1, sg1_b, t0); q4mu1_vlm[5] = v_f32_mac_b(c0.v2 + c1.v2, su1_b, t1);
        q4mu1_vlm[6] = v_f32_mac_b(c0.v3 + c1.v3, sg1_b, t2); q4mu1_vlm[7] = v_f32_mac_b(c0.v4 + c1.v4, su1_b, t3);
    }

    // Straight-line 2x-parallel SwiGLU + Per-128-Group FP8 Quant (deferred up load -> 0-NOP VPU packing!)
    const float64 xsv = (float64)xs_s;
    const float64_pair_t gp_a = {q4mu1_vlm[0] * xsv, q4mu1_vlm[2] * xsv};
    const float64_pair_t gp_b = {q4mu1_vlm[4] * xsv, q4mu1_vlm[6] * xsv};
    const float64_pair_t gfa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp_a));
    const float64_pair_t gfb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp_b));
    const float64 ca1 = v_f32_max_b(-v_f32_abs_b(gfa.v1), -87.0f), ca2 = v_f32_max_b(-v_f32_abs_b(gfa.v2), -87.0f);
    const float64 cb1 = v_f32_max_b(-v_f32_abs_b(gfb.v1), -87.0f), cb2 = v_f32_max_b(-v_f32_abs_b(gfb.v2), -87.0f);
    const float64 ta1 = ca1 * 1.4426950408889634f, ta2 = ca2 * 1.4426950408889634f;
    const float64 tb1 = cb1 * 1.4426950408889634f, tb2 = cb2 * 1.4426950408889634f;
    const int64 na1 = v_convert_f32_to_i32_b(ta1, SW_RHNE), na2 = v_convert_f32_to_i32_b(ta2, SW_RHNE);
    const int64 nb1 = v_convert_f32_to_i32_b(tb1, SW_RHNE), nb2 = v_convert_f32_to_i32_b(tb2, SW_RHNE);
    const float64 fa1 = ta1 - v_convert_i32_to_f32_b(na1, 0), fa2 = ta2 - v_convert_i32_to_f32_b(na2, 0);
    const float64 fb1 = tb1 - v_convert_i32_to_f32_b(nb1, 0), fb2 = tb2 - v_convert_i32_to_f32_b(nb2, 0);
    const float64 k0 = (float64)0.0096181291f, k1 = (float64)0.0555041087f, k2 = (float64)0.2402265070f;
    const float64 k3 = (float64)0.6931471806f, k4 = (float64)1.0f;
    float64 pa1 = v_f32_mac_b(0.0013333558f, fa1, k0), pa2 = v_f32_mac_b(0.0013333558f, fa2, k0);
    float64 pb1 = v_f32_mac_b(0.0013333558f, fb1, k0), pb2 = v_f32_mac_b(0.0013333558f, fb2, k0);
    pa1 = v_f32_mac_b(pa1, fa1, k1); pa2 = v_f32_mac_b(pa2, fa2, k1);
    pb1 = v_f32_mac_b(pb1, fb1, k1); pb2 = v_f32_mac_b(pb2, fb2, k1);
    pa1 = v_f32_mac_b(pa1, fa1, k2); pa2 = v_f32_mac_b(pa2, fa2, k2);
    pb1 = v_f32_mac_b(pb1, fb1, k2); pb2 = v_f32_mac_b(pb2, fb2, k2);
    pa1 = v_f32_mac_b(pa1, fa1, k3); pa2 = v_f32_mac_b(pa2, fa2, k3);
    pb1 = v_f32_mac_b(pb1, fb1, k3); pb2 = v_f32_mac_b(pb2, fb2, k3);
    pa1 = v_f32_mac_b(pa1, fa1, k4); pa2 = v_f32_mac_b(pa2, fa2, k4);
    pb1 = v_f32_mac_b(pb1, fb1, k4); pb2 = v_f32_mac_b(pb2, fb2, k4);
    const float64 ea1 = pa1 * as_float64((na1 + 127) << 23), ea2 = pa2 * as_float64((na2 + 127) << 23);
    const float64 eb1 = pb1 * as_float64((nb1 + 127) << 23), eb2 = pb2 * as_float64((nb2 + 127) << 23);
    const float64 da1 = 1.0f + ea1, da2 = 1.0f + ea2, db1 = 1.0f + eb1, db2 = 1.0f + eb2;
    const float64 nda1 = -da1, nda2 = -da2, ndb1 = -db1, ndb2 = -db2;
    const float64 two = (float64)2.0f;
    float64 ra1 = as_float64((int64)0x7ef311c3 - as_int64(da1)), ra2 = as_float64((int64)0x7ef311c3 - as_int64(da2));
    float64 rb1 = as_float64((int64)0x7ef311c3 - as_int64(db1)), rb2 = as_float64((int64)0x7ef311c3 - as_int64(db2));
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    ra1 = ra1 * v_f32_mac_b(nda1, ra1, two); ra2 = ra2 * v_f32_mac_b(nda2, ra2, two);
    rb1 = rb1 * v_f32_mac_b(ndb1, rb1, two); rb2 = rb2 * v_f32_mac_b(ndb2, rb2, two);
    const float64_pair_t up_a = {q4mu1_vlm[1] * xsv, q4mu1_vlm[3] * xsv};
    const float64_pair_t up_b = {q4mu1_vlm[5] * xsv, q4mu1_vlm[7] * xsv};
    const float64_pair_t ufa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_a));
    const float64_pair_t ufb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_b));
    const float64 ya1 = (gfa.v1 * v_f32_sel_less_f32_b(gfa.v1, 0.0f, ea1 * ra1, ra1)) * ufa.v1;
    const float64 ya2 = (gfa.v2 * v_f32_sel_less_f32_b(gfa.v2, 0.0f, ea2 * ra2, ra2)) * ufa.v2;
    const float64 yb1 = (gfb.v1 * v_f32_sel_less_f32_b(gfb.v1, 0.0f, eb1 * rb1, rb1)) * ufb.v1;
    const float64 yb2 = (gfb.v2 * v_f32_sel_less_f32_b(gfb.v2, 0.0f, eb2 * rb2, rb2)) * ufb.v2;
    const float64 mxa = q4mu1_max64(v_f32_max_b(v_f32_abs_b(ya1), v_f32_abs_b(ya2)));
    const float64 mxb = q4mu1_max64(v_f32_max_b(v_f32_abs_b(yb1), v_f32_abs_b(yb2)));
    const float64 scva = (mxa + 1e-8f) * (1.0f / 240.0f), scvb = (mxb + 1e-8f) * (1.0f / 240.0f);
    const float64 nsa = -scva, nsb = -scvb;
    float64 inva = as_float64((int64)0x7ef311c3 - as_int64(scva)), invb = as_float64((int64)0x7ef311c3 - as_int64(scvb));
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    inva = inva * v_f32_mac_b(nsa, inva, two); invb = invb * v_f32_mac_b(nsb, invb, two);
    const float64_pair_t qra = {ya1 * inva, ya2 * inva}, qrb = {yb1 * invb, yb2 * invb};
    int5 oca = {0, grp + 0, u, 0, 0}, ocb = {0, grp + 1, u, 0, 0};
    int5 sca = {grp + 0, u, 0, 0, 0}, scb = {grp + 1, u, 0, 0, 0};
    v_f8_st_tnsr(oca, act_f8, q4mu1_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qra)));
    v_f8_st_tnsr(ocb, act_f8, q4mu1_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qrb)));
    v_f32_st_tnsr_partial(sca, act_sc, scva, 0, 0);
    v_f32_st_tnsr_partial(scb, act_sc, scvb, 0, 0);
}
