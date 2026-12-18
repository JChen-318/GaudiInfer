// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Batched Multi-Slot (T<=32) Shared-Expert Deduplicated (cnt=1..4) Native FP8-MAC
// MXFP4 MoE Up-Proj + Clamped-ReLU2 + Per-256 Dynamic FP8 Quant.
// Identical inner FP8-MAC pipeline as m5_moe_up_mxfp4_f8_v4_gaudi2, generalized to U<=320 & t in 0..31!
// Tensors (dim 0 fastest):
//   lat_f8 f8  [K=768, T]
//   lat_sc f32 [64, 3, T]
//   u_exp  i32 [321]
//   u_cnt  i32 [320]
//   u_tok  i32 [320]
//   u_slot i32 [320]
//   w      u8  [N=4096, K/2=384, E=512]
//   bs     u8  [N=4096, K/32=24, E=512]
//   act_f8 f8  [N=4096, J=10, T]
//   act_sc f32 [64, 16, J=10, T]
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [24] (24 persistent TPCs).
#include "m5_math_gaudi2.h"

__local__ float64 m5u32_a[16];

#define M5U32_UNPACK(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5U32_BS_UNPACK(BS_U8, S0, S1) \
    const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
    const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
    const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
    const float64_pair_t S0 = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
    const float64_pair_t S1 = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_))

#define M5U32_C1_W(WW, X0, X1, RN, KN, DW, DX) do { \
        uchar256 lo_, hi_; M5U32_UNPACK((WW), lo_, hi_); \
        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        b0a = v_f8_mac_acc32_b(*((minifloat256*)&lo_), (X0), b0a, 0); \
        if (DX) { xc0[0] = (KN);     (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); } \
        b0b = v_f8_mac_acc32_b(*((minifloat256*)&hi_), (X1), b0b, 0); \
        if (DX) { xc0[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); } \
    } while (0)

#define M5U32_C2_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5U32_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
    } while (0)

#define M5U32_C3_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5U32_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
        xc2[0] = (KN);     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
        xc2[0] = (KN) + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8)); \
    } while (0)

#define M5U32_C4_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5U32_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
        xc2[0] = (KN);     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8)); \
        b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0); \
        xc3[0] = (KN);     x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
        xc2[0] = (KN) + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8)); \
        b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0); \
        xc3[0] = (KN) + 1; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8)); \
    } while (0)

#define M5U32_FOLD_VLM(Q, BB, TQ) do { \
        int5 lsc_ = {0, kb >> 3, (TQ), 0, 0}; \
        const float64 ls_ = v_f32_ld_g((__global__ float*)gen_addr(lsc_, lat_sc)); \
        m5u32_a[(Q)*4 + 0] = v_f32_mac_b((BB).v1, s0.v1 * ls_, m5u32_a[(Q)*4 + 0]); \
        m5u32_a[(Q)*4 + 1] = v_f32_mac_b((BB).v3, s0.v2 * ls_, m5u32_a[(Q)*4 + 1]); \
        m5u32_a[(Q)*4 + 2] = v_f32_mac_b((BB).v2, s1.v1 * ls_, m5u32_a[(Q)*4 + 2]); \
        m5u32_a[(Q)*4 + 3] = v_f32_mac_b((BB).v4, s1.v2 * ls_, m5u32_a[(Q)*4 + 3]); \
    } while (0)

void main(tensor lat_f8, tensor lat_sc, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor act_f8, tensor act_sc, float clamp_scale)
{
    const int tid = get_index_space_offset()[0];
    int5 uc = {320, 0, 0, 0, 0};
    int U = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
    if (U < 0) U = 0;
    if (U > 320) U = 320;
    const int total = U << 4;
    const float inv_scale = ink_srecip(clamp_scale);

    for (int wi = tid; wi < total; wi += 24) {
        const int u = wi >> 4;
        const int grp = wi & 15;
        const int n0 = grp << 8;

        int5 ec = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, u_exp));
        int cnt     = s_i32_ld_g((__global__ int*)gen_addr(ec, u_cnt));
        if (cnt < 1) continue;
        if (cnt > 4) cnt = 4;
        const int pt = s_i32_ld_g((__global__ int*)gen_addr(ec, u_tok));
        const int pj = s_i32_ld_g((__global__ int*)gen_addr(ec, u_slot));
        int ts[4], js[4];
        ts[0] = (pt >> 0)  & 31; js[0] = (pj >> 0)  & 15;
        ts[1] = (pt >> 8)  & 31; js[1] = (pj >> 8)  & 15;
        ts[2] = (pt >> 16) & 31; js[2] = (pj >> 16) & 15;
        ts[3] = (pt >> 24) & 31; js[3] = (pj >> 24) & 15;

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

        if (cnt == 1) {
            const int t0 = ts[0];
            float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
            int5 xc0 = {0, t0, 0, 0, 0};
            xc0[0] = 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc0[0] = 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc0[0] = 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc0[0] = 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            #pragma loop_unroll(1)
            for (int kb = 0; kb < 23; ++kb) {
                const int r = kb << 4, k = kb << 5;
                int5 lsc_ = {0, kb >> 3, t0, 0, 0};
                const float64 ls0 = v_f32_ld_g((__global__ float*)gen_addr(lsc_, lat_sc));
                float256 b0a = {0}, b0b = {0};
                M5U32_C1_W(w0, xa, xb, r + 4,  k + 4,  1, 1);
                M5U32_C1_W(w1, xd, xe, r + 5,  k + 6,  1, 1);
                M5U32_C1_W(w2, xa, xb, r + 6,  k + 8,  1, 1);
                M5U32_C1_W(w3, xd, xe, r + 7,  k + 10, 1, 1);
                M5U32_C1_W(w0, xa, xb, r + 8,  k + 12, 1, 1);
                M5U32_C1_W(w1, xd, xe, r + 9,  k + 14, 1, 1);
                M5U32_C1_W(w2, xa, xb, r + 10, k + 16, 1, 1);
                M5U32_C1_W(w3, xd, xe, r + 11, k + 18, 1, 1);
                M5U32_C1_W(w0, xa, xb, r + 12, k + 20, 1, 1);
                M5U32_C1_W(w1, xd, xe, r + 13, k + 22, 1, 1);
                M5U32_C1_W(w2, xa, xb, r + 14, k + 24, 1, 1);
                M5U32_C1_W(w3, xd, xe, r + 15, k + 26, 1, 1);
                M5U32_C1_W(w0, xa, xb, r + 16, k + 28, 1, 1);
                M5U32_C1_W(w1, xd, xe, r + 17, k + 30, 1, 1);
                const uchar256 bs_use = bs_cur;
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                M5U32_C1_W(w2, xa, xb, r + 18, k + 32, 1, 1);
                M5U32_C1_W(w3, xd, xe, r + 19, k + 34, 1, 1);
                M5U32_BS_UNPACK(bs_use, s0, s1);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0.v1 * ls0, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0.v2 * ls0, a0.v2);
                a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1.v1 * ls0, a1.v1);
                a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1.v2 * ls0, a1.v2);
            }
            {
                const int kb = 23, r = kb << 4, k = kb << 5;
                int5 lsc_ = {0, 2, t0, 0, 0};
                const float64 ls0 = v_f32_ld_g((__global__ float*)gen_addr(lsc_, lat_sc));
                float256 b0a = {0}, b0b = {0};
                M5U32_C1_W(w0, xa, xb, r + 4,  k + 4,  1, 1);
                M5U32_C1_W(w1, xd, xe, r + 5,  k + 6,  1, 1);
                M5U32_C1_W(w2, xa, xb, r + 6,  k + 8,  1, 1);
                M5U32_C1_W(w3, xd, xe, r + 7,  k + 10, 1, 1);
                M5U32_C1_W(w0, xa, xb, r + 8,  k + 12, 1, 1);
                M5U32_C1_W(w1, xd, xe, r + 9,  k + 14, 1, 1);
                M5U32_C1_W(w2, xa, xb, r + 10, k + 16, 1, 1);
                M5U32_C1_W(w3, xd, xe, r + 11, k + 18, 1, 1);
                M5U32_C1_W(w0, xa, xb, r + 12, k + 20, 1, 1);
                M5U32_C1_W(w1, xd, xe, r + 13, k + 22, 1, 1);
                M5U32_C1_W(w2, xa, xb, r + 14, k + 24, 1, 1);
                M5U32_C1_W(w3, xd, xe, r + 15, k + 26, 1, 1);
                M5U32_C1_W(w0, xa, xb, 0,      k + 28, 0, 1);
                M5U32_C1_W(w1, xd, xe, 0,      k + 30, 0, 1);
                M5U32_C1_W(w2, xa, xb, 0,      0,      0, 0);
                M5U32_C1_W(w3, xd, xe, 0,      0,      0, 0);
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0.v1 * ls0, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0.v2 * ls0, a0.v2);
                a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1.v1 * ls0, a1.v1);
                a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1.v2 * ls0, a1.v2);
            }
            m5u32_a[0] = a0.v1; m5u32_a[1] = a0.v2; m5u32_a[2] = a1.v1; m5u32_a[3] = a1.v2;
        } else if (cnt == 2) {
            const int t0 = ts[0], t1 = ts[1];
            float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
            float64_pair_t c0 = {0.0f, 0.0f}, c1 = {0.0f, 0.0f};
            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            xc0[0] = 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc1[0] = 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            #pragma loop_unroll(1)
            for (int kb = 0; kb < 23; ++kb) {
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5U32_C2_W(w0, r + 4, k + 2);
                    M5U32_C2_W(w1, r + 5, k + 4);
                    M5U32_C2_W(w2, r + 6, k + 6);
                    M5U32_C2_W(w3, r + 7, k + 8);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                int5 lsc0 = {0, kb >> 3, t0, 0, 0}, lsc1 = {0, kb >> 3, t1, 0, 0};
                const float64 ls0 = v_f32_ld_g((__global__ float*)gen_addr(lsc0, lat_sc));
                const float64 ls1 = v_f32_ld_g((__global__ float*)gen_addr(lsc1, lat_sc));
                a0.v1 = v_f32_mac_b(b0.v1, s0.v1 * ls0, a0.v1);
                a0.v2 = v_f32_mac_b(b0.v3, s0.v2 * ls0, a0.v2);
                a1.v1 = v_f32_mac_b(b0.v2, s1.v1 * ls0, a1.v1);
                a1.v2 = v_f32_mac_b(b0.v4, s1.v2 * ls0, a1.v2);
                c0.v1 = v_f32_mac_b(b1.v1, s0.v1 * ls1, c0.v1);
                c0.v2 = v_f32_mac_b(b1.v3, s0.v2 * ls1, c0.v2);
                c1.v1 = v_f32_mac_b(b1.v2, s1.v1 * ls1, c1.v1);
                c1.v2 = v_f32_mac_b(b1.v4, s1.v2 * ls1, c1.v2);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = 23;
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5U32_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                int5 lsc0 = {0, 2, t0, 0, 0}, lsc1 = {0, 2, t1, 0, 0};
                const float64 ls0 = v_f32_ld_g((__global__ float*)gen_addr(lsc0, lat_sc));
                const float64 ls1 = v_f32_ld_g((__global__ float*)gen_addr(lsc1, lat_sc));
                a0.v1 = v_f32_mac_b(b0.v1, s0.v1 * ls0, a0.v1);
                a0.v2 = v_f32_mac_b(b0.v3, s0.v2 * ls0, a0.v2);
                a1.v1 = v_f32_mac_b(b0.v2, s1.v1 * ls0, a1.v1);
                a1.v2 = v_f32_mac_b(b0.v4, s1.v2 * ls0, a1.v2);
                c0.v1 = v_f32_mac_b(b1.v1, s0.v1 * ls1, c0.v1);
                c0.v2 = v_f32_mac_b(b1.v3, s0.v2 * ls1, c0.v2);
                c1.v1 = v_f32_mac_b(b1.v2, s1.v1 * ls1, c1.v1);
                c1.v2 = v_f32_mac_b(b1.v4, s1.v2 * ls1, c1.v2);
            }
            m5u32_a[0] = a0.v1; m5u32_a[1] = a0.v2; m5u32_a[2] = a1.v1; m5u32_a[3] = a1.v2;
            m5u32_a[4] = c0.v1; m5u32_a[5] = c0.v2; m5u32_a[6] = c1.v1; m5u32_a[7] = c1.v2;
        } else if (cnt == 3) {
            const float64 z = 0.0f;
            for (int i = 0; i < 12; ++i) m5u32_a[i] = z;
            const int t0 = ts[0], t1 = ts[1], t2 = ts[2];
            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0}, xc2 = {0, t2, 0, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
            xc0[0] = 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc1[0] = 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            xc2[0] = 1; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
            #pragma loop_unroll(1)
            for (int kb = 0; kb < 23; ++kb) {
                float256 b0 = {0}, b1 = {0}, b2 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5U32_C3_W(w0, r + 4, k + 2);
                    M5U32_C3_W(w1, r + 5, k + 4);
                    M5U32_C3_W(w2, r + 6, k + 6);
                    M5U32_C3_W(w3, r + 7, k + 8);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                M5U32_FOLD_VLM(0, b0, t0); M5U32_FOLD_VLM(1, b1, t1); M5U32_FOLD_VLM(2, b2, t2);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = 23;
                float256 b0 = {0}, b1 = {0}, b2 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5U32_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    xc2[0] = k;     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    xc2[0] = k + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                M5U32_FOLD_VLM(0, b0, t0); M5U32_FOLD_VLM(1, b1, t1); M5U32_FOLD_VLM(2, b2, t2);
            }
        } else {
            const float64 z = 0.0f;
            for (int i = 0; i < 16; ++i) m5u32_a[i] = z;
            const int t0 = ts[0], t1 = ts[1], t2 = ts[2], t3 = ts[3];
            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
            int5 xc2 = {0, t2, 0, 0, 0}, xc3 = {0, t3, 0, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
            minifloat256 x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8));
            xc0[0] = 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
            xc1[0] = 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
            xc2[0] = 1; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
            xc3[0] = 1; minifloat256 x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8));
            #pragma loop_unroll(1)
            for (int kb = 0; kb < 23; ++kb) {
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5U32_C4_W(w0, r + 4, k + 2);
                    M5U32_C4_W(w1, r + 5, k + 4);
                    M5U32_C4_W(w2, r + 6, k + 6);
                    M5U32_C4_W(w3, r + 7, k + 8);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                M5U32_FOLD_VLM(0, b0, t0); M5U32_FOLD_VLM(1, b1, t1);
                M5U32_FOLD_VLM(2, b2, t2); M5U32_FOLD_VLM(3, b3, t3);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = 23;
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5U32_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    xc2[0] = k;     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
                    xc3[0] = k;     x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                    b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, lat_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, lat_f8));
                    xc2[0] = k + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, lat_f8));
                    xc3[0] = k + 1; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, lat_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                    b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0);
                }
                M5U32_BS_UNPACK(bs_cur, s0, s1);
                M5U32_FOLD_VLM(0, b0, t0); M5U32_FOLD_VLM(1, b1, t1);
                M5U32_FOLD_VLM(2, b2, t2); M5U32_FOLD_VLM(3, b3, t3);
            }
        }

        #pragma loop_unroll(1)
        for (int m = 0; m < cnt; ++m) {
            const int base = m << 2;
            const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b((float64_pair_t){m5u32_a[base + 0], m5u32_a[base + 1]}));
            const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b((float64_pair_t){m5u32_a[base + 2], m5u32_a[base + 3]}));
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

            int5 scc = {0, grp, js[m], ts[m], 0};
            v_f32_st_tnsr(scc, act_sc, sc_v);

            o0.v1 *= inv_s; o0.v2 *= inv_s;
            o1.v1 *= inv_s; o1.v2 *= inv_s;
            int5 oc = {n0, js[m], ts[m], 0, 0};
            v_f8_st_tnsr(oc, act_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(o0),
                                                        v_convert_f32_to_bf16_all_b(o1)));
        }
    }
}
