// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL T=1 Zero-Spill Native FP8-MAC (v_f8_mac_acc32_b + pipelined L0D v_f8_ld_g)
// MXFP4 MoE Up-Proj + 4-Way Interleaved [7/6] Pade Clamped Squared-ReLU + Per-256 Dynamic FP8 Quant.
// Tensors (dim 0 fastest):
//   lat_f8 f8  [K=768, T]
//   lat_sc f32 [64, 3, T]       (exclusive 256B line per 256-K group)
//   idx    i32 [J=10, T]
//   w      u8  [N=4096, K/2=384, E=512]
//   bs     u8  [N=4096, K/32=24, E=512]
//   act_f8 f8  [N=4096, J=10, T]
//   act_sc f32 [64, 16, J=10, T] (exclusive 256B line per 256-N group)
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [16 * J * T].
#include "m5_math_gaudi2.h"

#define M5_FP4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5_F8U_STEP(WW, X0, X1, RN, KN, DW, DX) do { \
        uchar256 lo_, hi_; \
        M5_FP4_UNPACK_ASH((WW), lo_, hi_); \
        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        b0a = v_f8_mac_acc32_b(*((minifloat256*)&lo_), (X0), b0a, 0); \
        if (DX) { xc[0] = (KN);     (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8)); } \
        b0b = v_f8_mac_acc32_b(*((minifloat256*)&hi_), (X1), b0b, 0); \
        if (DX) { xc[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8)); } \
    } while (0)

#define M5_F8U_SCALE_ACC_VRF(BS_U8, LS) do { \
        const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
        const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
        const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
        const float64_pair_t s0_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
        const float64_pair_t s1_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_)); \
        a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0_.v1 * (LS), a0.v1); \
        a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0_.v2 * (LS), a0.v2); \
        a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1_.v1 * (LS), a1.v1); \
        a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1_.v2 * (LS), a1.v2); \
    } while (0)

void main(tensor lat_f8, tensor lat_sc, tensor idx, tensor w, tensor bs, tensor act_f8, tensor act_sc, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int JJ = get_dim_size(idx, 0);
    const float inv_scale = ink_srecip(clamp_scale);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int u = wi >> 4;
        const int grp = wi & 15;
        const int t = u / JJ;
        const int j = u - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        const int n0 = grp << 8;
        if (e < 0) {
            int5 oc = {n0, j, t, 0, 0};
            v_f8_st_tnsr(oc, act_f8, (minifloat256)0);
            int5 scc = {0, grp, j, t, 0};
            v_f32_st_tnsr(scc, act_sc, (float64)1.0f);
            continue;
        }

        float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

        int5 xc = {0, t, 0, 0, 0};
        xc[0] = 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8));
        xc[0] = 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8));
        xc[0] = 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8));
        xc[0] = 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, lat_f8));

        #pragma loop_unroll(1)
        for (int kb = 0; kb < 23; ++kb) {
            const int r = kb << 4, k = kb << 5;
            int5 lsc_c = {0, kb >> 3, t, 0, 0};
            const float64 ls = v_f32_ld_g((__global__ float*)gen_addr(lsc_c, lat_sc));
            float256 b0a = {0}, b0b = {0};
            M5_F8U_STEP(w0, xa, xb, r + 4,  k + 4,  1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 5,  k + 6,  1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 6,  k + 8,  1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 7,  k + 10, 1, 1);
            M5_F8U_STEP(w0, xa, xb, r + 8,  k + 12, 1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 9,  k + 14, 1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 10, k + 16, 1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 11, k + 18, 1, 1);
            M5_F8U_STEP(w0, xa, xb, r + 12, k + 20, 1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 13, k + 22, 1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 14, k + 24, 1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 15, k + 26, 1, 1);
            M5_F8U_STEP(w0, xa, xb, r + 16, k + 28, 1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 17, k + 30, 1, 1);
            const uchar256 bs_use = bs_cur;
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            M5_F8U_STEP(w2, xa, xb, r + 18, k + 32, 1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 19, k + 34, 1, 1);
            M5_F8U_SCALE_ACC_VRF(bs_use, ls);
        }
        {
            const int kb = 23, r = kb << 4, k = kb << 5;
            int5 lsc_c = {0, 2, t, 0, 0};
            const float64 ls = v_f32_ld_g((__global__ float*)gen_addr(lsc_c, lat_sc));
            float256 b0a = {0}, b0b = {0};
            M5_F8U_STEP(w0, xa, xb, r + 4,  k + 4,  1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 5,  k + 6,  1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 6,  k + 8,  1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 7,  k + 10, 1, 1);
            M5_F8U_STEP(w0, xa, xb, r + 8,  k + 12, 1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 9,  k + 14, 1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 10, k + 16, 1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 11, k + 18, 1, 1);
            M5_F8U_STEP(w0, xa, xb, r + 12, k + 20, 1, 1);
            M5_F8U_STEP(w1, xd, xe, r + 13, k + 22, 1, 1);
            M5_F8U_STEP(w2, xa, xb, r + 14, k + 24, 1, 1);
            M5_F8U_STEP(w3, xd, xe, r + 15, k + 26, 1, 1);
            M5_F8U_STEP(w0, xa, xb, 0,      k + 28, 0, 1);
            M5_F8U_STEP(w1, xd, xe, 0,      k + 30, 0, 1);
            M5_F8U_STEP(w2, xa, xb, 0,      0,      0, 0);
            M5_F8U_STEP(w3, xd, xe, 0,      0,      0, 0);
            M5_F8U_SCALE_ACC_VRF(bs_cur, ls);
        }

        // Epilogue: 4-way interleaved [7/6] Pade Clamped Squared-ReLU + Per-256 Dynamic FP8 Quant!
        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a0));
        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a1));
        const float64 x0 = v_f32_min_b(v_f32_max_b(fa.v1 * inv_scale, 0.0f), 4.97f);
        const float64 x1 = v_f32_min_b(v_f32_max_b(fa.v2 * inv_scale, 0.0f), 4.97f);
        const float64 x2 = v_f32_min_b(v_f32_max_b(fb.v1 * inv_scale, 0.0f), 4.97f);
        const float64 x3 = v_f32_min_b(v_f32_max_b(fb.v2 * inv_scale, 0.0f), 4.97f);
        const float64 q0 = x0 * x0, q1 = x1 * x1, q2 = x2 * x2, q3 = x3 * x3;

        float64 n0v = q0 + 378.0f, n1v = q1 + 378.0f, n2v = q2 + 378.0f, n3v = q3 + 378.0f;
        n0v = v_f32_mac_b(n0v, q0, 17325.0f);  n1v = v_f32_mac_b(n1v, q1, 17325.0f);
        n2v = v_f32_mac_b(n2v, q2, 17325.0f);  n3v = v_f32_mac_b(n3v, q3, 17325.0f);
        n0v = v_f32_mac_b(n0v, q0, 135135.0f); n1v = v_f32_mac_b(n1v, q1, 135135.0f);
        n2v = v_f32_mac_b(n2v, q2, 135135.0f); n3v = v_f32_mac_b(n3v, q3, 135135.0f);

        float64 d0v = v_f32_mac_b(q0, 28.0f, 3150.0f), d1v = v_f32_mac_b(q1, 28.0f, 3150.0f);
        float64 d2v = v_f32_mac_b(q2, 28.0f, 3150.0f), d3v = v_f32_mac_b(q3, 28.0f, 3150.0f);
        d0v = v_f32_mac_b(d0v, q0, 62370.0f);  d1v = v_f32_mac_b(d1v, q1, 62370.0f);
        d2v = v_f32_mac_b(d2v, q2, 62370.0f);  d3v = v_f32_mac_b(d3v, q3, 62370.0f);
        d0v = v_f32_mac_b(d0v, q0, 135135.0f); d1v = v_f32_mac_b(d1v, q1, 135135.0f);
        d2v = v_f32_mac_b(d2v, q2, 135135.0f); d3v = v_f32_mac_b(d3v, q3, 135135.0f);

        float64 rv0 = as_float64((int64)0x7ef311c3 - as_int64(d0v));
        float64 rv1 = as_float64((int64)0x7ef311c3 - as_int64(d1v));
        float64 rv2 = as_float64((int64)0x7ef311c3 - as_int64(d2v));
        float64 rv3 = as_float64((int64)0x7ef311c3 - as_int64(d3v));
        rv0 = rv0 * (2.0f - d0v * rv0); rv1 = rv1 * (2.0f - d1v * rv1);
        rv2 = rv2 * (2.0f - d2v * rv2); rv3 = rv3 * (2.0f - d3v * rv3);
        rv0 = rv0 * (2.0f - d0v * rv0); rv1 = rv1 * (2.0f - d1v * rv1);
        rv2 = rv2 * (2.0f - d2v * rv2); rv3 = rv3 * (2.0f - d3v * rv3);

        float64_pair_t cp0, cp1;
        cp0.v1 = v_f32_min_b((n0v * x0) * rv0, 1.0f) * clamp_scale;
        cp0.v2 = v_f32_min_b((n1v * x1) * rv1, 1.0f) * clamp_scale;
        cp1.v1 = v_f32_min_b((n2v * x2) * rv2, 1.0f) * clamp_scale;
        cp1.v2 = v_f32_min_b((n3v * x3) * rv3, 1.0f) * clamp_scale;

        const float64_pair_t cb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(cp0));
        const float64_pair_t cb1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(cp1));
        float64_pair_t o0, o1;
        o0.v1 = cb0.v1 * cb0.v1; o0.v2 = cb0.v2 * cb0.v2;
        o1.v1 = cb1.v1 * cb1.v1; o1.v2 = cb1.v2 * cb1.v2;

        const float64 rmax = m5_r_max64(v_f32_max_b(v_f32_max_b(o0.v1, o0.v2), v_f32_max_b(o1.v1, o1.v2)));
        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);

        int5 scc = {0, grp, j, t, 0};
        v_f32_st_tnsr(scc, act_sc, sc_v);

        o0.v1 *= inv_s; o0.v2 *= inv_s;
        o1.v1 *= inv_s; o1.v2 *= inv_s;
        int5 oc = {n0, j, t, 0, 0};
        v_f8_st_tnsr(oc, act_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(o0),
                                                    v_convert_f32_to_bf16_all_b(o1)));
    }
}
