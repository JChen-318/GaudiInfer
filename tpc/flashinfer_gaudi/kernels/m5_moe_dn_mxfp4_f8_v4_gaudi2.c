// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL T=4 Shared-Expert Deduplicated (cnt=1..4) Zero-Spill Native FP8-MAC
// (v_f8_mac_acc32_b + pipelined L0D v_f8_ld_g w/ dedicated per-token IRF coords xc0..xc3!)
// MXFP4 MoE Down-Proj (KS=2 or 4).
// Tensors (dim 0 fastest):
//   act_f8 f8   [K=4096, J=10, 4]
//   act_sc f32  [64, 16, J=10, 4]
//   u_exp  i32  [41]
//   u_cnt  i32  [40]
//   u_tok  i32  [4, 40]
//   u_slot i32  [4, 40]
//   w      u8   [N=768, K/2=2048, E=512]
//   bs     u8   [N=768, K/32=128, E=512]
//   ys     bf16 [N=768, J*KS, 4]
// Index space: [24] (24 persistent TPCs). Params: none.

__local__ float64 m5d4_a[16];

#define M5D4_UNPACK(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5D4_BS_UNPACK(BS_U8, S0, S1) \
    const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
    const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
    const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
    const float64_pair_t S0 = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
    const float64_pair_t S1 = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_))

#define M5D4_C1_W(WW, X0, X1, RN, KN, DW, DX) do { \
        uchar256 lo_, hi_; M5D4_UNPACK((WW), lo_, hi_); \
        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        b0a = v_f8_mac_acc32_b(*((minifloat256*)&lo_), (X0), b0a, 0); \
        if (DX) { xc0[0] = (KN);     (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
        b0b = v_f8_mac_acc32_b(*((minifloat256*)&hi_), (X1), b0b, 0); \
        if (DX) { xc0[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
    } while (0)

#define M5D4_C2_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5D4_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
    } while (0)

#define M5D4_C3_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5D4_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
        xc2[0] = (KN);     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
        xc2[0] = (KN) + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8)); \
    } while (0)

#define M5D4_C4_W(WW, RN, KN) do { \
        uchar256 lo_, hi_; M5D4_UNPACK((WW), lo_, hi_); \
        wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
        xc0[0] = (KN);     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
        xc1[0] = (KN);     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
        xc2[0] = (KN);     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8)); \
        b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0); \
        xc3[0] = (KN);     x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8)); \
        b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
        xc0[0] = (KN) + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
        b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
        xc1[0] = (KN) + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
        b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
        xc2[0] = (KN) + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8)); \
        b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0); \
        xc3[0] = (KN) + 1; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8)); \
    } while (0)

#define M5D4_FOLD_VLM(Q, BB, JQ, TQ) do { \
        int5 asc_ = {0, kb >> 3, (JQ), (TQ), 0}; \
        const float64 as_ = v_f32_ld_g((__global__ float*)gen_addr(asc_, act_sc)); \
        m5d4_a[(Q)*4 + 0] = v_f32_mac_b((BB).v1, s0.v1 * as_, m5d4_a[(Q)*4 + 0]); \
        m5d4_a[(Q)*4 + 1] = v_f32_mac_b((BB).v3, s0.v2 * as_, m5d4_a[(Q)*4 + 1]); \
        m5d4_a[(Q)*4 + 2] = v_f32_mac_b((BB).v2, s1.v1 * as_, m5d4_a[(Q)*4 + 2]); \
        m5d4_a[(Q)*4 + 3] = v_f32_mac_b((BB).v4, s1.v2 * as_, m5d4_a[(Q)*4 + 3]); \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor ys)
{
    const int tid = get_index_space_offset()[0];
    int5 uc = {40, 0, 0, 0, 0};
    int U = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
    if (U < 0) U = 0;
    if (U > 40) U = 40;
    const int KS = get_dim_size(ys, 1) / 10;   // 2 or 4
    const int NB = 128 / KS;                   // 64 or 32
    const int per_u = 3 * KS;
    const int total = U * per_u;

    for (int wi = tid; wi < total; wi += 24) {
        const int u = wi / per_u;
        const int rem = wi - u * per_u;
        const int ks = rem / 3;
        const int grp = rem - ks * 3;
        const int n0 = grp << 8;

        int5 ec = {u, 0, 0, 0, 0};
        const int e   = s_i32_ld_g((__global__ int*)gen_addr(ec, u_exp));
        int cnt       = s_i32_ld_g((__global__ int*)gen_addr(ec, u_cnt));
        if (cnt < 1) continue;
        if (cnt > 4) cnt = 4;
        int5 mc = {0, u, 0, 0, 0};
        const int packed = s_i32_ld_g((__global__ int*)gen_addr(mc, u_tok));
        (void)u_slot;
        int ts[4], js[4];
        ts[0] = (packed >> 4)  & 3; js[0] = (packed >> 0)  & 15;
        ts[1] = (packed >> 12) & 3; js[1] = (packed >> 8)  & 15;
        ts[2] = (packed >> 20) & 3; js[2] = (packed >> 16) & 15;
        ts[3] = (packed >> 28) & 3; js[3] = (packed >> 24) & 15;

        const int kb0 = ks * NB;
        const int kb_last = kb0 + NB - 1;
        const int r0 = kb0 << 4;
        const int k0 = kb0 << 5;

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb0;    uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

        if (cnt == 1) {
            const int t0 = ts[0], j0 = js[0];
            float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
            int5 xc0 = {k0, j0, t0, 0, 0};
            xc0[0] = k0 + 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc0[0] = k0 + 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc0[0] = k0 + 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc0[0] = k0 + 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb_last; ++kb) {
                const int r = kb << 4, k = kb << 5;
                int5 asc = {0, kb >> 3, j0, t0, 0};
                const float64 as0 = v_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
                float256 b0a = {0}, b0b = {0};
                M5D4_C1_W(w0, xa, xb, r + 4,  k + 4,  1, 1);
                M5D4_C1_W(w1, xd, xe, r + 5,  k + 6,  1, 1);
                M5D4_C1_W(w2, xa, xb, r + 6,  k + 8,  1, 1);
                M5D4_C1_W(w3, xd, xe, r + 7,  k + 10, 1, 1);
                M5D4_C1_W(w0, xa, xb, r + 8,  k + 12, 1, 1);
                M5D4_C1_W(w1, xd, xe, r + 9,  k + 14, 1, 1);
                M5D4_C1_W(w2, xa, xb, r + 10, k + 16, 1, 1);
                M5D4_C1_W(w3, xd, xe, r + 11, k + 18, 1, 1);
                M5D4_C1_W(w0, xa, xb, r + 12, k + 20, 1, 1);
                M5D4_C1_W(w1, xd, xe, r + 13, k + 22, 1, 1);
                M5D4_C1_W(w2, xa, xb, r + 14, k + 24, 1, 1);
                M5D4_C1_W(w3, xd, xe, r + 15, k + 26, 1, 1);
                M5D4_C1_W(w0, xa, xb, r + 16, k + 28, 1, 1);
                M5D4_C1_W(w1, xd, xe, r + 17, k + 30, 1, 1);
                const uchar256 bs_use = bs_cur;
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                M5D4_C1_W(w2, xa, xb, r + 18, k + 32, 1, 1);
                M5D4_C1_W(w3, xd, xe, r + 19, k + 34, 1, 1);
                M5D4_BS_UNPACK(bs_use, s0, s1);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0.v1 * as0, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0.v2 * as0, a0.v2);
                a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1.v1 * as0, a1.v1);
                a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1.v2 * as0, a1.v2);
            }
            {
                const int kb = kb_last, r = kb << 4, k = kb << 5;
                int5 asc = {0, kb >> 3, j0, t0, 0};
                const float64 as0 = v_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
                float256 b0a = {0}, b0b = {0};
                M5D4_C1_W(w0, xa, xb, r + 4,  k + 4,  1, 1);
                M5D4_C1_W(w1, xd, xe, r + 5,  k + 6,  1, 1);
                M5D4_C1_W(w2, xa, xb, r + 6,  k + 8,  1, 1);
                M5D4_C1_W(w3, xd, xe, r + 7,  k + 10, 1, 1);
                M5D4_C1_W(w0, xa, xb, r + 8,  k + 12, 1, 1);
                M5D4_C1_W(w1, xd, xe, r + 9,  k + 14, 1, 1);
                M5D4_C1_W(w2, xa, xb, r + 10, k + 16, 1, 1);
                M5D4_C1_W(w3, xd, xe, r + 11, k + 18, 1, 1);
                M5D4_C1_W(w0, xa, xb, r + 12, k + 20, 1, 1);
                M5D4_C1_W(w1, xd, xe, r + 13, k + 22, 1, 1);
                M5D4_C1_W(w2, xa, xb, r + 14, k + 24, 1, 1);
                M5D4_C1_W(w3, xd, xe, r + 15, k + 26, 1, 1);
                M5D4_C1_W(w0, xa, xb, 0,      k + 28, 0, 1);
                M5D4_C1_W(w1, xd, xe, 0,      k + 30, 0, 1);
                M5D4_C1_W(w2, xa, xb, 0,      0,      0, 0);
                M5D4_C1_W(w3, xd, xe, 0,      0,      0, 0);
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0.v1 * as0, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0.v2 * as0, a0.v2);
                a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1.v1 * as0, a1.v1);
                a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1.v2 * as0, a1.v2);
            }
            int5 oc = {n0, j0 * KS + ks, t0, 0, 0};
            v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(a0));
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(a1));
        } else if (cnt == 2) {
            const int t0 = ts[0], t1 = ts[1], j0 = js[0], j1 = js[1];
            float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
            float64_pair_t c0 = {0.0f, 0.0f}, c1 = {0.0f, 0.0f};
            int5 xc0 = {k0, j0, t0, 0, 0}, xc1 = {k0, j1, t1, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            xc0[0] = k0 + 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc1[0] = k0 + 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb_last; ++kb) {
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5D4_C2_W(w0, r + 4, k + 2);
                    M5D4_C2_W(w1, r + 5, k + 4);
                    M5D4_C2_W(w2, r + 6, k + 6);
                    M5D4_C2_W(w3, r + 7, k + 8);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                int5 asc0 = {0, kb >> 3, j0, t0, 0}, asc1 = {0, kb >> 3, j1, t1, 0};
                const float64 as0 = v_f32_ld_g((__global__ float*)gen_addr(asc0, act_sc));
                const float64 as1 = v_f32_ld_g((__global__ float*)gen_addr(asc1, act_sc));
                a0.v1 = v_f32_mac_b(b0.v1, s0.v1 * as0, a0.v1);
                a0.v2 = v_f32_mac_b(b0.v3, s0.v2 * as0, a0.v2);
                a1.v1 = v_f32_mac_b(b0.v2, s1.v1 * as0, a1.v1);
                a1.v2 = v_f32_mac_b(b0.v4, s1.v2 * as0, a1.v2);
                c0.v1 = v_f32_mac_b(b1.v1, s0.v1 * as1, c0.v1);
                c0.v2 = v_f32_mac_b(b1.v3, s0.v2 * as1, c0.v2);
                c1.v1 = v_f32_mac_b(b1.v2, s1.v1 * as1, c1.v1);
                c1.v2 = v_f32_mac_b(b1.v4, s1.v2 * as1, c1.v2);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = kb_last;
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5D4_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                int5 asc0 = {0, kb >> 3, j0, t0, 0}, asc1 = {0, kb >> 3, j1, t1, 0};
                const float64 as0 = v_f32_ld_g((__global__ float*)gen_addr(asc0, act_sc));
                const float64 as1 = v_f32_ld_g((__global__ float*)gen_addr(asc1, act_sc));
                a0.v1 = v_f32_mac_b(b0.v1, s0.v1 * as0, a0.v1);
                a0.v2 = v_f32_mac_b(b0.v3, s0.v2 * as0, a0.v2);
                a1.v1 = v_f32_mac_b(b0.v2, s1.v1 * as0, a1.v1);
                a1.v2 = v_f32_mac_b(b0.v4, s1.v2 * as0, a1.v2);
                c0.v1 = v_f32_mac_b(b1.v1, s0.v1 * as1, c0.v1);
                c0.v2 = v_f32_mac_b(b1.v3, s0.v2 * as1, c0.v2);
                c1.v1 = v_f32_mac_b(b1.v2, s1.v1 * as1, c1.v1);
                c1.v2 = v_f32_mac_b(b1.v4, s1.v2 * as1, c1.v2);
            }
            int5 oc0 = {n0, j0 * KS + ks, t0, 0, 0};
            v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(a0));
            oc0[0] = n0 + 128;
            v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(a1));
            int5 oc1 = {n0, j1 * KS + ks, t1, 0, 0};
            v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(c0));
            oc1[0] = n0 + 128;
            v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(c1));
        } else if (cnt == 3) {
            const float64 z = 0.0f;
            for (int i = 0; i < 12; ++i) m5d4_a[i] = z;
            const int t0 = ts[0], t1 = ts[1], t2 = ts[2];
            const int j0 = js[0], j1 = js[1], j2 = js[2];
            int5 xc0 = {k0, j0, t0, 0, 0}, xc1 = {k0, j1, t1, 0, 0}, xc2 = {k0, j2, t2, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
            xc0[0] = k0 + 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc1[0] = k0 + 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            xc2[0] = k0 + 1; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb_last; ++kb) {
                float256 b0 = {0}, b1 = {0}, b2 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5D4_C3_W(w0, r + 4, k + 2);
                    M5D4_C3_W(w1, r + 5, k + 4);
                    M5D4_C3_W(w2, r + 6, k + 6);
                    M5D4_C3_W(w3, r + 7, k + 8);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                M5D4_FOLD_VLM(0, b0, j0, t0); M5D4_FOLD_VLM(1, b1, j1, t1); M5D4_FOLD_VLM(2, b2, j2, t2);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = kb_last;
                float256 b0 = {0}, b1 = {0}, b2 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5D4_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    xc2[0] = k;     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    xc2[0] = k + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                M5D4_FOLD_VLM(0, b0, j0, t0); M5D4_FOLD_VLM(1, b1, j1, t1); M5D4_FOLD_VLM(2, b2, j2, t2);
            }
            for (int m = 0; m < 3; ++m) {
                const int base = m << 2;
                float64_pair_t ra = {m5d4_a[base + 0], m5d4_a[base + 1]};
                float64_pair_t rb = {m5d4_a[base + 2], m5d4_a[base + 3]};
                int5 oc = {n0, js[m] * KS + ks, ts[m], 0, 0};
                v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
                oc[0] = n0 + 128;
                v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
            }
        } else {
            const float64 z = 0.0f;
            for (int i = 0; i < 16; ++i) m5d4_a[i] = z;
            const int t0 = ts[0], t1 = ts[1], t2 = ts[2], t3 = ts[3];
            const int j0 = js[0], j1 = js[1], j2 = js[2], j3 = js[3];
            int5 xc0 = {k0, j0, t0, 0, 0}, xc1 = {k0, j1, t1, 0, 0};
            int5 xc2 = {k0, j2, t2, 0, 0}, xc3 = {k0, j3, t3, 0, 0};
            minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
            minifloat256 x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8));
            xc0[0] = k0 + 1; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
            xc1[0] = k0 + 1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
            xc2[0] = k0 + 1; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
            xc3[0] = k0 + 1; minifloat256 x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8));
            #pragma loop_unroll(1)
            for (int kb = kb0; kb < kb_last; ++kb) {
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 4) + (h << 2);
                    const int k = r << 1;
                    M5D4_C4_W(w0, r + 4, k + 2);
                    M5D4_C4_W(w1, r + 5, k + 4);
                    M5D4_C4_W(w2, r + 6, k + 6);
                    M5D4_C4_W(w3, r + 7, k + 8);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                M5D4_FOLD_VLM(0, b0, j0, t0); M5D4_FOLD_VLM(1, b1, j1, t1);
                M5D4_FOLD_VLM(2, b2, j2, t2); M5D4_FOLD_VLM(3, b3, j3, t3);
                bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            }
            {
                const int kb = kb_last;
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 16; ++s) {
                    const int r = (kb << 4) + s, k = r << 1;
                    wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    uchar256 lo_, hi_; M5D4_UNPACK(ww, lo_, hi_);
                    xc0[0] = k;     x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k;     x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    xc2[0] = k;     x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
                    xc3[0] = k;     x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                    b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0);
                    xc0[0] = k + 1; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                    xc1[0] = k + 1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                    xc2[0] = k + 1; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, act_f8));
                    xc3[0] = k + 1; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, act_f8));
                    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                    b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0);
                }
                M5D4_BS_UNPACK(bs_cur, s0, s1);
                M5D4_FOLD_VLM(0, b0, j0, t0); M5D4_FOLD_VLM(1, b1, j1, t1);
                M5D4_FOLD_VLM(2, b2, j2, t2); M5D4_FOLD_VLM(3, b3, j3, t3);
            }
            for (int m = 0; m < 4; ++m) {
                const int base = m << 2;
                float64_pair_t ra = {m5d4_a[base + 0], m5d4_a[base + 1]};
                float64_pair_t rb = {m5d4_a[base + 2], m5d4_a[base + 3]};
                int5 oc = {n0, js[m] * KS + ks, ts[m], 0, 0};
                v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
                oc[0] = n0 + 128;
                v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
            }
        }
    }
}
