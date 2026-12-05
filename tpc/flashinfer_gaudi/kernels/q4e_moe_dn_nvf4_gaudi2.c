// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp NVFP4 routed-expert down-proj GEMV (LUT-free, Direct & Synapse safe).
// Derived from ink_dmoe_dn9_nvf4_gaudi2.c: exact 5-op NVF4_UNPACK_ASH + 4-stage SWP + block-16 scaling.
// Tensors (dim 0 fastest):
//   act  bf16 [F=640, J=10, T]
//   idx  i32  [J=10, T]
//   w    u8   [H=2560, F/2=320, E=512]   (256-col interleaved, low nibble=even k, high nibble=odd k)
//   bs   f8   [H=2560, F/16=40, E=512]   (256-col interleaved, Gaudi2 fp8_143(scale / 8))
//   g    f32  [E=512]                    (down_s2 * 512)
//   ys   bf16 [H=2560, J=10, T]
// Index space: [NG * J * T] where NG = H / 256 = 10, J = 10 -> 100 * T. Params: none.

#define NVF4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

void main(tensor act, tensor idx, tensor w, tensor bs, tensor g, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 1) * 2;
    const int NB = K >> 4;
    const int NG = get_dim_size(w, 0) >> 8;  // 2560 / 256 = 10
    const int JJ = get_dim_size(idx, 0);     // 10

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int u = wi / NG;
        const int grp = wi - u * NG;
        const int t = u / JJ;
        const int j = u - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        const int n0 = grp << 8;
        if (e < 0) {
            int5 oc = {n0, j, t, 0, 0};
            v_bf16_st_tnsr(oc, ys, (bfloat128)0);
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, ys, (bfloat128)0);
            continue;
        }

        float128 a0 = {0}, b0 = {0};
        int5 wc = {n0, 0, e, 0, 0};
        int5 bc = {n0, 0, e, 0, 0};
        int5 xc = {0, j, t, 0, 0};

        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define PIPE_DN(WW, XA, XB, R_NEXT, K_NEXT, DO_W, DO_X) do { \
            uchar256 lo_, hi_; \
            NVF4_UNPACK_ASH((WW), lo_, hi_); \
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
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            float128 ba = {0}, bb = {0};
            PIPE_DN(w0, xa, xb, r + 4,  k + 4,  1, 1);
            PIPE_DN(w1, xd, xe, r + 5,  k + 6,  1, 1);
            PIPE_DN(w2, xa, xb, r + 6,  k + 8,  1, 1);
            PIPE_DN(w3, xd, xe, r + 7,  k + 10, 1, 1);
            PIPE_DN(w0, xa, xb, r + 8,  k + 12, 1, 1);
            PIPE_DN(w1, xd, xe, r + 9,  k + 14, 1, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_DN(w2, xa, xb, r + 10, k + 16, 1, 1);
            PIPE_DN(w3, xd, xe, r + 11, k + 18, 1, 1);
            a0 = v_f32_mac_x2_b(ba, sc.v1, sc.v3, a0, 0);
            b0 = v_f32_mac_x2_b(bb, sc.v2, sc.v4, b0, 0);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            float128 ba = {0}, bb = {0};
            PIPE_DN(w0, xa, xb, r + 4, k + 4,  1, 1);
            PIPE_DN(w1, xd, xe, r + 5, k + 6,  1, 1);
            PIPE_DN(w2, xa, xb, r + 6, k + 8,  1, 1);
            PIPE_DN(w3, xd, xe, r + 7, k + 10, 1, 1);
            PIPE_DN(w0, xa, xb, 0,     k + 12, 0, 1);
            PIPE_DN(w1, xd, xe, 0,     k + 14, 0, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            PIPE_DN(w2, xa, xb, 0,     0,      0, 0);
            PIPE_DN(w3, xd, xe, 0,     0,      0, 0);
            a0 = v_f32_mac_x2_b(ba, sc.v1, sc.v3, a0, 0);
            b0 = v_f32_mac_x2_b(bb, sc.v2, sc.v4, b0, 0);
        }
#undef PIPE_DN

        int5 gc = {e, 0, 0, 0, 0};
        const float64 sd = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, g));
        float64_pair_t ra, rb;
        ra.v1 = a0.v1 * sd; ra.v2 = a0.v2 * sd;
        rb.v1 = b0.v1 * sd; rb.v2 = b0.v2 * sd;
        int5 oc = {n0, j, t, 0, 0};
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
        oc[0] = n0 + 128;
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
    }
}
