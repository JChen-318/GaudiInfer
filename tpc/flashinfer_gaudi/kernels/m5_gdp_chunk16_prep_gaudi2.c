// SPDX-License-Identifier: Apache-2.0
// Mistral 5 GDP Chunk-16 WY Prep (C=16 tokens -> 48 Householder-3 steps padded to 64, LUT-free).
// Outer-h a_log/dt_bias hoisting, 4x-unrolled db loader (16 concurrent scalar HBM loads),
// 64-lane vectorized softplus+sigmoid+intra-group prefix-sum+2-way exp, 4-way interleaved M5_SUM64_X4
// + 2-Newton M5_RSQRT64_X4, cross-token qkv prefetch, and 3-way interleaved K/V emission (0 VLM arrays!).
// Tensors (dim 0 fastest):
//   qkv     bf16 [16896, T]            (T % 16 == 0, NC = T / 16)
//   db      bf16 [96, T]
//   a_log   f32  [24]
//   dt_bias f32  [24]
//   q_n     bf16 [128, 16, NC*24]
//   q_dec   bf16 [128, 16, NC*24]
//   k_n     bf16 [128, 64, NC*24]
//   k_dec   bf16 [128, 64, NC*24]
//   k_bw    bf16 [128, 64, NC*24]
//   v_b     bf16 [64,  64, NC*24]
//   g_step  f32  [64,  NC*24]
//   beta_o  f32  [64,  NC*24]
//   gl_out  f32  [1, 1, NC*24]
// Index space: [24, NC]. Params: none.
#include "m5_math_gaudi2.h"

// 4-way zero-stall interleaved 64-lane F32 rsqrt (2 Newton steps: ~2e-6 rel err, 1000x finer than BF16!)
#define M5_RSQRT64_X4(X0, X1, X2, X3, R0, R1, R2, R3) do { \
        const float64 _h0 = (X0) * 0.5f, _h1 = (X1) * 0.5f, _h2 = (X2) * 0.5f, _h3 = (X3) * 0.5f; \
        float64 _r0 = as_float64((int64)0x5f3759df - (as_int64((X0)) >> 1)); \
        float64 _r1 = as_float64((int64)0x5f3759df - (as_int64((X1)) >> 1)); \
        float64 _r2 = as_float64((int64)0x5f3759df - (as_int64((X2)) >> 1)); \
        float64 _r3 = as_float64((int64)0x5f3759df - (as_int64((X3)) >> 1)); \
        _r0 = _r0 * (1.5f - _h0 * (_r0 * _r0)); _r1 = _r1 * (1.5f - _h1 * (_r1 * _r1)); \
        _r2 = _r2 * (1.5f - _h2 * (_r2 * _r2)); _r3 = _r3 * (1.5f - _h3 * (_r3 * _r3)); \
        (R0) = _r0 * (1.5f - _h0 * (_r0 * _r0)); (R1) = _r1 * (1.5f - _h1 * (_r1 * _r1)); \
        (R2) = _r2 * (1.5f - _h2 * (_r2 * _r2)); (R3) = _r3 * (1.5f - _h3 * (_r3 * _r3)); \
    } while (0)

// 2-way interleaved ink_exp (F32, 64 lanes)
#define M5_PREP_EXP2(X0, X1, O0, O1) do { \
        const float64 _xc0 = v_f32_min_b(v_f32_max_b((X0), -87.0f), 88.0f); \
        const float64 _xc1 = v_f32_min_b(v_f32_max_b((X1), -87.0f), 88.0f); \
        const float64 _t0 = _xc0 * 1.4426950408889634f; \
        const float64 _t1 = _xc1 * 1.4426950408889634f; \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        (O0) = _p0 * as_float64((_n0 + 127) << 23); \
        (O1) = _p1 * as_float64((_n1 + 127) << 23); \
    } while (0)

void main(tensor qkv, tensor db, tensor a_log, tensor dt_bias,
          tensor q_n, tensor q_dec, tensor k_n, tensor k_dec, tensor k_bw,
          tensor v_b, tensor g_step, tensor beta_o, tensor gl_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;
    const uint64 ulanes = read_lane_id_4b_b();
    const int64 ilanes = (int64)ulanes;
    const bfloat128 zb = (bfloat128)0;

    // Precompute butterfly masks + pure intra-group prefix-sum masks + repeat-3 mask ONCE
    const uint64 l8     = ulanes & 7u;
    const uint64 g1_bit = (ulanes & 8u) << 2;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4   = *((uchar256*)&c4u);
    const uchar256 c2   = *((uchar256*)&c2u);
    const uchar256 c1   = *((uchar256*)&c1u);

    const uint64 sh1u   = (((l8 - 1u) & 7u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 sh2u   = (((l8 - 2u) & 7u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 sh4u   = (((l8 - 4u) & 7u) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 sh1  = *((uchar256*)&sh1u);
    const uchar256 sh2  = *((uchar256*)&sh2u);
    const uchar256 sh4  = *((uchar256*)&sh4u);

    const int64 tok3    = (ilanes * 43) >> 7;
    const int64 mod3    = ilanes - tok3 * 3;
    const uint64 r3u    = v_u32_sel_less_i32_b(ilanes, 48,
                              (uint64)(0x80 | ((tok3 & 8) << 2) | (tok3 & 7)), 0x80u) * 0x01010101u;
    const uchar256 rep3_mask = *((uchar256*)&r3u);
    const float64 base_recip = v_f32_sel_less_i32_b(ilanes, 16, 2.0f, 1.0f);

    const int c_start = start[1];
    const int nc_cnt  = end[1] - c_start;

    #pragma loop_unroll(1)
    for (int h = start[0]; h < end[0]; ++h) {
        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb   = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));
        const int b_base = 24 + h * 3;
        const int q_off  = h * 128;
        const int k0_off = 3072 + h * 384;
        const int v0_off = 12288 + h * 192;
        const int c_rot  = (nc_cnt > 1) ? (h % nc_cnt) : 0;
        const int lt_rot = (h * 3) & 15;

        #pragma loop_unroll(1)
        for (int ci = 0; ci < nc_cnt; ++ci) {
            int cr = ci + c_rot;
            if (cr >= nc_cnt) cr -= nc_cnt;
            const int c  = c_start + cr;
            const int t0 = c << 4;
            const int bh = c * 24 + h;

            // 4x-unrolled db loader: 16 concurrent scalar HBM loads in flight + 4 independent VPU chains!
            float64 db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            #pragma loop_unroll(1)
            for (int lt = 0; lt < 16; lt += 4) {
                const int ta = t0 + lt, tb = ta + 1, tc = ta + 2, td = ta + 3;
                int5 a0 = {h, ta, 0, 0, 0}, a1 = {b_base, ta, 0, 0, 0}, a2 = {b_base + 1, ta, 0, 0, 0}, a3 = {b_base + 2, ta, 0, 0, 0};
                int5 b0 = {h, tb, 0, 0, 0}, b1 = {b_base, tb, 0, 0, 0}, b2 = {b_base + 1, tb, 0, 0, 0}, b3 = {b_base + 2, tb, 0, 0, 0};
                int5 c0 = {h, tc, 0, 0, 0}, c1 = {b_base, tc, 0, 0, 0}, c2 = {b_base + 1, tc, 0, 0, 0}, c3 = {b_base + 2, tc, 0, 0, 0};
                int5 d0 = {h, td, 0, 0, 0}, d1 = {b_base, td, 0, 0, 0}, d2 = {b_base + 1, td, 0, 0, 0}, d3 = {b_base + 2, td, 0, 0, 0};
                const bf16 xa0 = s_bf16_ld_g((__global__ bf16*)gen_addr(a0, db));
                const bf16 xa1 = s_bf16_ld_g((__global__ bf16*)gen_addr(a1, db));
                const bf16 xa2 = s_bf16_ld_g((__global__ bf16*)gen_addr(a2, db));
                const bf16 xa3 = s_bf16_ld_g((__global__ bf16*)gen_addr(a3, db));
                const bf16 xb0 = s_bf16_ld_g((__global__ bf16*)gen_addr(b0, db));
                const bf16 xb1 = s_bf16_ld_g((__global__ bf16*)gen_addr(b1, db));
                const bf16 xb2 = s_bf16_ld_g((__global__ bf16*)gen_addr(b2, db));
                const bf16 xb3 = s_bf16_ld_g((__global__ bf16*)gen_addr(b3, db));
                const bf16 xc0 = s_bf16_ld_g((__global__ bf16*)gen_addr(c0, db));
                const bf16 xc1 = s_bf16_ld_g((__global__ bf16*)gen_addr(c1, db));
                const bf16 xc2 = s_bf16_ld_g((__global__ bf16*)gen_addr(c2, db));
                const bf16 xc3 = s_bf16_ld_g((__global__ bf16*)gen_addr(c3, db));
                const bf16 xd0 = s_bf16_ld_g((__global__ bf16*)gen_addr(d0, db));
                const bf16 xd1 = s_bf16_ld_g((__global__ bf16*)gen_addr(d1, db));
                const bf16 xd2 = s_bf16_ld_g((__global__ bf16*)gen_addr(d2, db));
                const bf16 xd3 = s_bf16_ld_g((__global__ bf16*)gen_addr(d3, db));

                db0 = v_f32_sel_eq_i32_b(ilanes, lt + 0,  (float)xa0 + dtb, db0);
                db1 = v_f32_sel_eq_i32_b(ilanes, lt + 16, (float)xa1,       db1);
                db2 = v_f32_sel_eq_i32_b(ilanes, lt + 32, (float)xa2,       db2);
                db3 = v_f32_sel_eq_i32_b(ilanes, lt + 48, (float)xa3,       db3);
                db0 = v_f32_sel_eq_i32_b(ilanes, lt + 1,  (float)xb0 + dtb, db0);
                db1 = v_f32_sel_eq_i32_b(ilanes, lt + 17, (float)xb1,       db1);
                db2 = v_f32_sel_eq_i32_b(ilanes, lt + 33, (float)xb2,       db2);
                db3 = v_f32_sel_eq_i32_b(ilanes, lt + 49, (float)xb3,       db3);
                db0 = v_f32_sel_eq_i32_b(ilanes, lt + 2,  (float)xc0 + dtb, db0);
                db1 = v_f32_sel_eq_i32_b(ilanes, lt + 18, (float)xc1,       db1);
                db2 = v_f32_sel_eq_i32_b(ilanes, lt + 34, (float)xc2,       db2);
                db3 = v_f32_sel_eq_i32_b(ilanes, lt + 50, (float)xc3,       db3);
                db0 = v_f32_sel_eq_i32_b(ilanes, lt + 3,  (float)xd0 + dtb, db0);
                db1 = v_f32_sel_eq_i32_b(ilanes, lt + 19, (float)xd1,       db1);
                db2 = v_f32_sel_eq_i32_b(ilanes, lt + 35, (float)xd2,       db2);
                db3 = v_f32_sel_eq_i32_b(ilanes, lt + 51, (float)xd3,       db3);
            }
            const float64 db_in = (db0 + db1) + (db2 + db3);

            // Single 64-lane vectorized pass: all 16 softplus + all 48 sigmoid simultaneously!
            const float64 ev = ink_exp(-v_f32_abs_b(db_in));
            const float64 rv = ink_recip(base_recip + ev);
            const float64 sig_v = v_f32_sel_less_f32_b(db_in, 0.0f, ev * rv, rv);

            const float64 u  = ev * rv;
            const float64 u2 = u * u;
            float64 sp_p = 0.1111111111f;
            sp_p = v_f32_mac_b(sp_p, u2, 0.1428571429f);
            sp_p = v_f32_mac_b(sp_p, u2, 0.2f);
            sp_p = v_f32_mac_b(sp_p, u2, 0.3333333333f);
            sp_p = v_f32_mac_b(sp_p, u2, 1.0f);
            float64 g_tok = (v_f32_max_b(db_in, 0.0f) + (2.0f * u) * sp_p) * neg_a;

            g_tok += v_f32_sel_geq_u32_b(l8, 1u, v_f32_shuffle_b(g_tok, sh1, 0, g_tok), 0.0f);
            g_tok += v_f32_sel_geq_u32_b(l8, 2u, v_f32_shuffle_b(g_tok, sh2, 0, g_tok), 0.0f);
            g_tok += v_f32_sel_geq_u32_b(l8, 4u, v_f32_shuffle_b(g_tok, sh4, 0, g_tok), 0.0f);
            g_tok += v_f32_sel_geq_i32_b(ilanes, 8, v_f32_shuffle_b(g_tok, (uchar256)(unsigned char)0x87, 0, g_tok), 0.0f);

            const float64 gt_all = v_f32_mov_dual_group_all_b(g_tok, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const float64 g_end_v = v_f32_shuffle_b(gt_all, (uchar256)(unsigned char)0xa7, 0, gt_all);
            float64 exp_g_all, exp_dec_all;
            M5_PREP_EXP2(gt_all, g_end_v - gt_all, exp_g_all, exp_dec_all);

            const float64 b0_all = v_f32_mov_dual_group_all_b(sig_v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 b1_all = v_f32_mov_dual_group_all_b(sig_v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            const float64 b2_all = v_f32_mov_dual_group_all_b(sig_v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

            const float64 g_vec = v_f32_sel_less_i32_b(ilanes, 48, v_f32_shuffle_b(gt_all, rep3_mask, 0, gt_all), 0.0f);
            const float64 b0_r  = v_f32_shuffle_b(b0_all, rep3_mask, 0, b0_all);
            const float64 b1_r  = v_f32_shuffle_b(b1_all, rep3_mask, 0, b1_all);
            const float64 b2_r  = v_f32_shuffle_b(b2_all, rep3_mask, 0, b2_all);
            const float64 b_vec = v_f32_sel_less_i32_b(ilanes, 48,
                                      v_f32_sel_eq_i32_b(mod3, 0, b0_r,
                                          v_f32_sel_eq_i32_b(mod3, 1, b1_r, b2_r)), 0.0f);

            int5 gc = {0, bh, 0, 0, 0};
            v_f32_st_tnsr(gc, g_step, g_vec);
            v_f32_st_tnsr(gc, beta_o, b_vec);
            int5 glc = {0, 0, bh, 0, 0};
            const float64 exp_end_v = v_f32_shuffle_b(exp_g_all, (uchar256)(unsigned char)0xa7, 0, exp_g_all);
            v_f32_st_tnsr_partial(glc, gl_out, exp_end_v, 0, 0);

            // Prime cross-token qkv prefetch for staggered first token
            const int t_first = t0 + lt_rot;
            int5 qc  = {q_off,        t_first, 0, 0, 0};
            int5 k0c = {k0_off,       t_first, 0, 0, 0};
            int5 k1c = {k0_off + 128, t_first, 0, 0, 0};
            int5 k2c = {k0_off + 256, t_first, 0, 0, 0};
            bfloat128 qb  = v_bf16_ld_tnsr_b(qc,  qkv, SW_L0CS);
            bfloat128 k0b = v_bf16_ld_tnsr_b(k0c, qkv, SW_L0CS);
            bfloat128 k1b = v_bf16_ld_tnsr_b(k1c, qkv, SW_L0CS);
            bfloat128 k2b = v_bf16_ld_tnsr_b(k2c, qkv, SW_L0CS);

            // Single-pass token loop: 3-way interleaved K/V emission (zero VPU stalls, zero VLM arrays!)
            #pragma loop_unroll(1)
            for (int li = 0; li < 16; ++li) {
                const int lt  = (li + lt_rot) & 15;
                const int nlt = (li + 1 < 16) ? ((li + 1 + lt_rot) & 15) : lt;
                const int t   = t0 + lt;
                const int nt  = t0 + nlt;
                const int s0  = lt * 3;

                int5 v0c = {v0_off,       t, 0, 0, 0};
                int5 v1c = {v0_off + 64,  t, 0, 0, 0};
                int5 v2c = {v0_off + 128, t, 0, 0, 0};
                const bfloat128 v0b = v_bf16_ld_tnsr_b(v0c, qkv, SW_L0CS);
                const bfloat128 v1b = v_bf16_ld_tnsr_b(v1c, qkv, SW_L0CS);
                const bfloat128 v2b = v_bf16_ld_tnsr_b(v2c, qkv, SW_L0CS);

                const float64_pair_t qf  = v_convert_bf16_to_f32_all_b(qb);
                const float64_pair_t k0f = v_convert_bf16_to_f32_all_b(k0b);
                const float64_pair_t k1f = v_convert_bf16_to_f32_all_b(k1b);
                const float64_pair_t k2f = v_convert_bf16_to_f32_all_b(k2b);

                qc[1] = nt; k0c[1] = nt; k1c[1] = nt; k2c[1] = nt;
                qb  = v_bf16_ld_tnsr_b(qc,  qkv, SW_L0CS);
                k0b = v_bf16_ld_tnsr_b(k0c, qkv, SW_L0CS);
                k1b = v_bf16_ld_tnsr_b(k1c, qkv, SW_L0CS);
                k2b = v_bf16_ld_tnsr_b(k2c, qkv, SW_L0CS);

                float64 sq  = v_f32_mac_b(qf.v1,  qf.v1,  qf.v2  * qf.v2);
                float64 sk0 = v_f32_mac_b(k0f.v1, k0f.v1, k0f.v2 * k0f.v2);
                float64 sk1 = v_f32_mac_b(k1f.v1, k1f.v1, k1f.v2 * k1f.v2);
                float64 sk2 = v_f32_mac_b(k2f.v1, k2f.v1, k2f.v2 * k2f.v2);

                M5_SUM64_X4(sq, sk0, sk1, sk2, c4, c2, c1);
                sq += 1.0e-6f; sk0 += 1.0e-6f; sk1 += 1.0e-6f; sk2 += 1.0e-6f;
                float64 nq, nk0, nk1, nk2;
                M5_RSQRT64_X4(sq, sk0, sk1, sk2, nq, nk0, nk1, nk2);
                nq = nq * q_scale;

                const uchar256 lmk = (uchar256)(unsigned char)(0x80 | ((lt & 8) << 2) | (lt & 7));
                const float64 veg  = v_f32_shuffle_b(exp_g_all,   lmk, 0, exp_g_all);
                const float64 vdec = v_f32_shuffle_b(exp_dec_all, lmk, 0, exp_dec_all);
                const float64 vbt0 = v_f32_shuffle_b(b0_all,      lmk, 0, b0_all);
                const float64 vbt1 = v_f32_shuffle_b(b1_all,      lmk, 0, b1_all);
                const float64 vbt2 = v_f32_shuffle_b(b2_all,      lmk, 0, b2_all);

                const float64 vbg0 = vbt0 * veg;
                const float64 vbg1 = vbt1 * veg;
                const float64 vbg2 = vbt2 * veg;

                float64_pair_t qp, qdp, k0p, k1p, k2p, b0p, b1p, b2p, d0p, d1p, d2p;
                qp.v1  = qf.v1  * nq;  qp.v2  = qf.v2  * nq;
                qdp.v1 = qp.v1  * veg; qdp.v2 = qp.v2  * veg;
                k0p.v1 = k0f.v1 * nk0; k0p.v2 = k0f.v2 * nk0;
                k1p.v1 = k1f.v1 * nk1; k1p.v2 = k1f.v2 * nk1;
                k2p.v1 = k2f.v1 * nk2; k2p.v2 = k2f.v2 * nk2;

                b0p.v1 = k0p.v1 * vbg0; b0p.v2 = k0p.v2 * vbg0;
                b1p.v1 = k1p.v1 * vbg1; b1p.v2 = k1p.v2 * vbg1;
                b2p.v1 = k2p.v1 * vbg2; b2p.v2 = k2p.v2 * vbg2;

                d0p.v1 = k0p.v1 * vdec; d0p.v2 = k0p.v2 * vdec;
                d1p.v1 = k1p.v1 * vdec; d1p.v2 = k1p.v2 * vdec;
                d2p.v1 = k2p.v1 * vdec; d2p.v2 = k2p.v2 * vdec;

                int5 oq = {0, lt, bh, 0, 0};
                v_bf16_st_tnsr(oq, q_n,   v_convert_f32_to_bf16_all_b(qp));
                v_bf16_st_tnsr(oq, q_dec, v_convert_f32_to_bf16_all_b(qdp));

                int5 ok = {0, s0, bh, 0, 0};
                v_bf16_st_tnsr(ok, k_n,   v_convert_f32_to_bf16_all_b(k0p));
                v_bf16_st_tnsr(ok, k_bw,  v_convert_f32_to_bf16_all_b(b0p));
                v_bf16_st_tnsr(ok, k_dec, v_convert_f32_to_bf16_all_b(d0p));
                ok[1] = s0 + 1;
                v_bf16_st_tnsr(ok, k_n,   v_convert_f32_to_bf16_all_b(k1p));
                v_bf16_st_tnsr(ok, k_bw,  v_convert_f32_to_bf16_all_b(b1p));
                v_bf16_st_tnsr(ok, k_dec, v_convert_f32_to_bf16_all_b(d1p));
                ok[1] = s0 + 2;
                v_bf16_st_tnsr(ok, k_n,   v_convert_f32_to_bf16_all_b(k2p));
                v_bf16_st_tnsr(ok, k_bw,  v_convert_f32_to_bf16_all_b(b2p));
                v_bf16_st_tnsr(ok, k_dec, v_convert_f32_to_bf16_all_b(d2p));

                const float64_pair_t v0f = v_convert_bf16_to_f32_all_b(v0b);
                const float64_pair_t v1f = v_convert_bf16_to_f32_all_b(v1b);
                const float64_pair_t v2f = v_convert_bf16_to_f32_all_b(v2b);
                float64_pair_t vp0, vp1, vp2;
                vp0.v1 = v0f.v1 * vbt0; vp0.v2 = v0f.v2 * vbt0;
                vp1.v1 = v1f.v1 * vbt1; vp1.v2 = v1f.v2 * vbt1;
                vp2.v1 = v2f.v1 * vbt2; vp2.v2 = v2f.v2 * vbt2;
                int5 ov = {0, s0, bh, 0, 0};
                v_bf16_st_tnsr_partial(ov, v_b, v_convert_f32_to_bf16_all_b(vp0), 63, 0);
                ov[1] = s0 + 1;
                v_bf16_st_tnsr_partial(ov, v_b, v_convert_f32_to_bf16_all_b(vp1), 63, 0);
                ov[1] = s0 + 2;
                v_bf16_st_tnsr_partial(ov, v_b, v_convert_f32_to_bf16_all_b(vp2), 63, 0);
            }

            // Zero padded rows 48..63
            for (int si = 0; si < 16; ++si) {
                const int s = 48 + ((si + h) & 15);
                int5 ok = {0, s, bh, 0, 0};
                v_bf16_st_tnsr(ok, k_n, zb);
                v_bf16_st_tnsr(ok, k_dec, zb);
                v_bf16_st_tnsr(ok, k_bw, zb);
                v_bf16_st_tnsr_partial(ok, v_b, zb, 63, 0);
            }
        }
    }
}
