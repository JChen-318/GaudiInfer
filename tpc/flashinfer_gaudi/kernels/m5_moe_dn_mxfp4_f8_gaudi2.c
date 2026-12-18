// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL T=1 Zero-Spill Native FP8-MAC (v_f8_mac_acc32_b + pipelined L0D v_f8_ld_g)
// MXFP4 MoE Down-Proj (KS=1 or 4). 100% branchless kb loop + ZERO VLM inner-loop traffic!
// Tensors (dim 0 fastest):
//   act_f8 f8   [K=4096, J=10, T]
//   act_sc f32  [64, 16, J=10, T]  (exclusive 256B line per 256-K group)
//   idx    i32  [J=10, T]
//   w      u8   [N=768, K/2=2048, E=512]
//   bs     u8   [N=768, K/32=128, E=512]
//   ys     bf16 [N=768, J*KS, T]
// Index space: [3 * KS * J * T]. Params: none.

#define M5_FP4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5_F8D_STEP(WW, X0, X1, RN, KN, DW, DX) do { \
        uchar256 lo_, hi_; \
        M5_FP4_UNPACK_ASH((WW), lo_, hi_); \
        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        b0a = v_f8_mac_acc32_b(*((minifloat256*)&lo_), (X0), b0a, 0); \
        if (DX) { xc[0] = (KN);     (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
        b0b = v_f8_mac_acc32_b(*((minifloat256*)&hi_), (X1), b0b, 0); \
        if (DX) { xc[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
    } while (0)

#define M5_F8D_SCALE_ACC_VRF(BS_U8, AS) do { \
        const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
        const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
        const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
        const float64_pair_t s0_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
        const float64_pair_t s1_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_)); \
        a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s0_.v1 * (AS), a0.v1); \
        a0.v2 = v_f32_mac_b(b0a.v3 + b0b.v3, s0_.v2 * (AS), a0.v2); \
        a1.v1 = v_f32_mac_b(b0a.v2 + b0b.v2, s1_.v1 * (AS), a1.v1); \
        a1.v2 = v_f32_mac_b(b0a.v4 + b0b.v4, s1_.v2 * (AS), a1.v2); \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor idx, tensor w, tensor bs, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;   // 3
    const int JJ = get_dim_size(idx, 0);      // 10
    const int KS = get_dim_size(ys, 1) / JJ;  // 1, 2, or 4
    const int NB = 128 / KS;                  // 128, 64, or 32

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int u = wi / NG;
        const int grp = wi - u * NG;
        const int uk = u / KS;
        const int ks = u - uk * KS;
        const int t = uk / JJ;
        const int j = uk - t * JJ;
        const int out_slot = j * KS + ks;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        const int n0 = grp << 8;
        if (e < 0) {
            int5 oc = {n0, out_slot, t, 0, 0};
            v_bf16_st_tnsr(oc, ys, (bfloat128)0);
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, ys, (bfloat128)0);
            continue;
        }

        const int kb0 = ks * NB;
        const int kb_last = kb0 + NB - 1;
        const int r0 = kb0 << 4;
        const int k0 = kb0 << 5;

        float64_pair_t a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb0;    uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

        int5 xc = {k0, j, t, 0, 0};
        xc[0] = k0 + 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k0 + 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k0 + 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = k0 + 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));

        #pragma loop_unroll(1)
        for (int kb = kb0; kb < kb_last; ++kb) {
            const int r = kb << 4, k = kb << 5;
            int5 asc = {0, kb >> 3, j, t, 0};
            const float64 as_v = v_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
            float256 b0a = {0}, b0b = {0};
            M5_F8D_STEP(w0, xa, xb, r + 4,  k + 4,  1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 5,  k + 6,  1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 6,  k + 8,  1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 7,  k + 10, 1, 1);
            M5_F8D_STEP(w0, xa, xb, r + 8,  k + 12, 1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 9,  k + 14, 1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 10, k + 16, 1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 11, k + 18, 1, 1);
            M5_F8D_STEP(w0, xa, xb, r + 12, k + 20, 1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 13, k + 22, 1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 14, k + 24, 1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 15, k + 26, 1, 1);
            M5_F8D_STEP(w0, xa, xb, r + 16, k + 28, 1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 17, k + 30, 1, 1);
            const uchar256 bs_use = bs_cur;
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            M5_F8D_STEP(w2, xa, xb, r + 18, k + 32, 1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 19, k + 34, 1, 1);
            M5_F8D_SCALE_ACC_VRF(bs_use, as_v);
        }
        {
            const int kb = kb_last, r = kb << 4, k = kb << 5;
            int5 asc = {0, kb >> 3, j, t, 0};
            const float64 as_v = v_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
            float256 b0a = {0}, b0b = {0};
            M5_F8D_STEP(w0, xa, xb, r + 4,  k + 4,  1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 5,  k + 6,  1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 6,  k + 8,  1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 7,  k + 10, 1, 1);
            M5_F8D_STEP(w0, xa, xb, r + 8,  k + 12, 1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 9,  k + 14, 1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 10, k + 16, 1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 11, k + 18, 1, 1);
            M5_F8D_STEP(w0, xa, xb, r + 12, k + 20, 1, 1);
            M5_F8D_STEP(w1, xd, xe, r + 13, k + 22, 1, 1);
            M5_F8D_STEP(w2, xa, xb, r + 14, k + 24, 1, 1);
            M5_F8D_STEP(w3, xd, xe, r + 15, k + 26, 1, 1);
            M5_F8D_STEP(w0, xa, xb, 0,      k + 28, 0, 1);
            M5_F8D_STEP(w1, xd, xe, 0,      k + 30, 0, 1);
            M5_F8D_STEP(w2, xa, xb, 0,      0,      0, 0);
            M5_F8D_STEP(w3, xd, xe, 0,      0,      0, 0);
            M5_F8D_SCALE_ACC_VRF(bs_cur, as_v);
        }

        int5 oc = {n0, out_slot, t, 0, 0};
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(a0));
        oc[0] = n0 + 128;
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(a1));
    }
}
