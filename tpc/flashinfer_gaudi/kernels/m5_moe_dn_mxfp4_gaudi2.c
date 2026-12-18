// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MXFP4 routed-expert down-proj GEMV (LUT-free, Direct & Synapse safe).
// Block-32 MXFP4: exact 5-op M5_FP4_UNPACK_ASH + 2-op UE8M0+6 scale -> exact E2M1 * 2^(e - 127).
// Tensors (dim 0 fastest):
//   act  bf16 [K=4096, J=10, T]
//   idx  i32  [J=10, T]
//   w    u8   [N=768, K/2=2048, E=512]   (256-col interleaved along N)
//   bs   u8   [N=768, K/32=128, E=512]   (256-col interleaved along N; UE8M0+6 exponent)
//   ys   bf16 [N=768, J*KS, T]           (KS=1 -> 30*T items; KS=4 -> 120*T items = exact 5/TPC at T=1!)
// Index space: [NG * KS * J * T] where NG = N / 256 = 3, J = 10, KS = dim1(ys) / J. Params: none.

#define M5_FP4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5_SCALE_ACC(BS_U8, BA, BB, A0, B0) do { \
        const ushort128 bu_ = *((ushort128*)&(BS_U8)); \
        const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
        const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
        const float64_pair_t s0_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b0_)); \
        const float64_pair_t s1_ = v_convert_bf16_to_f32_all_b(*((bfloat128*)&b1_)); \
        (A0) = v_f32_mac_x2_b((BA), s0_.v1, s0_.v2, (A0), 0); \
        (B0) = v_f32_mac_x2_b((BB), s1_.v1, s1_.v2, (B0), 0); \
    } while (0)

void main(tensor act, tensor idx, tensor w, tensor bs, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 1) * 2;
    const int NB_TOT = K >> 5;               // K / 32 = 128
    const int NG = get_dim_size(w, 0) >> 8;  // N / 256 = 3
    const int JJ = get_dim_size(idx, 0);     // 10
    const int KS = get_dim_size(ys, 1) / JJ; // 1 or 4
    const int NB = NB_TOT / KS;              // 128 or 32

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

        float128 a0 = {0}, b0 = {0};
        int5 wc = {n0, 0, e, 0, 0};
        int5 bc = {n0, 0, e, 0, 0};
        int5 xc = {0, j, t, 0, 0};

        wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb0;    uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = k0 + 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = k0 + 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = k0 + 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = k0 + 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define PIPE_DN(WW, XA, XB, R_NEXT, K_NEXT, DO_W, DO_X) do { \
            uchar256 lo_, hi_; \
            M5_FP4_UNPACK_ASH((WW), lo_, hi_); \
            if (DO_W) { wc[1] = (R_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
            const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
            ba = v_bf16_mac_acc32_b(pl_.v1, (XA), ba, 0); \
            bb = v_bf16_mac_acc32_b(pl_.v2, (XA), bb, 0); \
            if (DO_X) { xc[0] = (K_NEXT); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
            ba = v_bf16_mac_acc32_b(ph_.v1, (XB), ba, 0); \
            bb = v_bf16_mac_acc32_b(ph_.v2, (XB), bb, 0); \
            if (DO_X) { xc[0] = (K_NEXT) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
        } while (0)

#pragma loop_unroll(1)
        for (int kb = kb0; kb < kb_last; ++kb) {
            const int r = kb << 4, k = kb << 5;
            float128 ba = {0}, bb = {0};
            PIPE_DN(w0, xa, xb, r + 4,  k + 4,  1, 1);
            PIPE_DN(w1, xd, xe, r + 5,  k + 6,  1, 1);
            PIPE_DN(w2, xa, xb, r + 6,  k + 8,  1, 1);
            PIPE_DN(w3, xd, xe, r + 7,  k + 10, 1, 1);
            PIPE_DN(w0, xa, xb, r + 8,  k + 12, 1, 1);
            PIPE_DN(w1, xd, xe, r + 9,  k + 14, 1, 1);
            PIPE_DN(w2, xa, xb, r + 10, k + 16, 1, 1);
            PIPE_DN(w3, xd, xe, r + 11, k + 18, 1, 1);
            PIPE_DN(w0, xa, xb, r + 12, k + 20, 1, 1);
            PIPE_DN(w1, xd, xe, r + 13, k + 22, 1, 1);
            PIPE_DN(w2, xa, xb, r + 14, k + 24, 1, 1);
            PIPE_DN(w3, xd, xe, r + 15, k + 26, 1, 1);
            PIPE_DN(w0, xa, xb, r + 16, k + 28, 1, 1);
            PIPE_DN(w1, xd, xe, r + 17, k + 30, 1, 1);
            const uchar256 bs_use = bs_cur;
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_DN(w2, xa, xb, r + 18, k + 32, 1, 1);
            PIPE_DN(w3, xd, xe, r + 19, k + 34, 1, 1);
            M5_SCALE_ACC(bs_use, ba, bb, a0, b0);
        }
        {
            const int kb = kb_last, r = kb << 4, k = kb << 5;
            float128 ba = {0}, bb = {0};
            PIPE_DN(w0, xa, xb, r + 4,  k + 4,  1, 1);
            PIPE_DN(w1, xd, xe, r + 5,  k + 6,  1, 1);
            PIPE_DN(w2, xa, xb, r + 6,  k + 8,  1, 1);
            PIPE_DN(w3, xd, xe, r + 7,  k + 10, 1, 1);
            PIPE_DN(w0, xa, xb, r + 8,  k + 12, 1, 1);
            PIPE_DN(w1, xd, xe, r + 9,  k + 14, 1, 1);
            PIPE_DN(w2, xa, xb, r + 10, k + 16, 1, 1);
            PIPE_DN(w3, xd, xe, r + 11, k + 18, 1, 1);
            PIPE_DN(w0, xa, xb, r + 12, k + 20, 1, 1);
            PIPE_DN(w1, xd, xe, r + 13, k + 22, 1, 1);
            PIPE_DN(w2, xa, xb, r + 14, k + 24, 1, 1);
            PIPE_DN(w3, xd, xe, r + 15, k + 26, 1, 1);
            PIPE_DN(w0, xa, xb, 0,      k + 28, 0, 1);
            PIPE_DN(w1, xd, xe, 0,      k + 30, 0, 1);
            PIPE_DN(w2, xa, xb, 0,      0,      0, 0);
            PIPE_DN(w3, xd, xe, 0,      0,      0, 0);
            M5_SCALE_ACC(bs_cur, ba, bb, a0, b0);
        }
#undef PIPE_DN

        float64_pair_t ra, rb;
        ra.v1 = a0.v1; ra.v2 = a0.v2;
        rb.v1 = b0.v1; rb.v2 = b0.v2;
        int5 oc = {n0, out_slot, t, 0, 0};
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
        oc[0] = n0 + 128;
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
    }
}
