// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill Bit-Exact BF16 NVFP4 MoE Down Projection (m1 queue: cnt == 1).
// Index space: [24] (24 TPCs). Params: none.

#define D4_UNPACK(WW, LO, HI) do { \
    const char256 ws_ = *((char256*)&(WW)); \
    const char256 w4_ = ws_ << 4; \
    const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
    const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
    (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

void main(tensor act, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 1) * 2;
    const int NB = K >> 4;
    const int NG = get_dim_size(w, 0) >> 8;
    const int MAX_M = get_dim_size(u_tok, 0);
    const int u_sh  = (MAX_M > 8) ? 6 : 5;
    const int k0_m  = (MAX_M > 8) ? 15 : 7;
    const int c_off = (MAX_M > 8) ? 160 : 80;

    int5 ucnt_c = {c_off, 0, 0, 0, 0};
    const int UC = s_i32_ld_g((__global__ int*)gen_addr(ucnt_c, u_chunks));
    const int total = UC * NG;

    for (int tid = start[0]; tid < end[0]; ++tid)
    for (int wi = tid; wi < total; wi += 24) {
        const int idx_u = wi / NG;
        const int grp = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_chunks));
        const int u  = code >> u_sh;
        const int k0 = (code >> 2) & k0_m;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        int5 tc = {k0, u, 0, 0, 0};
        const int ts0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
        const int js0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
        const int n0 = grp << 8;

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        int5 xc0 = {0, js0, ts0, 0, 0};
        float128 aa0 = {0}, ab0 = {0};
        xc0[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
        xc0[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
        xc0[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));
        xc0[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act));

#define D1P(WW, XA, XB, RN, KN, DW, DX) do { \
    uchar256 lo_, hi_; D4_UNPACK((WW), lo_, hi_); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
    ba0 = v_bf16_mac_acc32_b(pl_.v1, (XA), ba0, 0); bb0 = v_bf16_mac_acc32_b(pl_.v2, (XA), bb0, 0); \
    if (DX) { xc0[0] = (KN); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
    ba0 = v_bf16_mac_acc32_b(ph_.v1, (XB), ba0, 0); bb0 = v_bf16_mac_acc32_b(ph_.v2, (XB), bb0, 0); \
    if (DX) { xc0[0] = (KN)+1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, act)); } \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            float128 ba0 = {0}, bb0 = {0};
            D1P(w0, xa, xb, r+4,  k+4,  1, 1); D1P(w1, xd, xe, r+5,  k+6,  1, 1);
            D1P(w2, xa, xb, r+6,  k+8,  1, 1); D1P(w3, xd, xe, r+7,  k+10, 1, 1);
            D1P(w0, xa, xb, r+8,  k+12, 1, 1); D1P(w1, xd, xe, r+9,  k+14, 1, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            D1P(w2, xa, xb, r+10, k+16, 1, 1); D1P(w3, xd, xe, r+11, k+18, 1, 1);
            aa0 = v_f32_mac_x2_b(ba0, sc.v1, sc.v3, aa0, 0);
            ab0 = v_f32_mac_x2_b(bb0, sc.v2, sc.v4, ab0, 0);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            float128 ba0 = {0}, bb0 = {0};
            D1P(w0, xa, xb, r+4, k+4,  1, 1); D1P(w1, xd, xe, r+5, k+6,  1, 1);
            D1P(w2, xa, xb, r+6, k+8,  1, 1); D1P(w3, xd, xe, r+7, k+10, 1, 1);
            D1P(w0, xa, xb, 0,   k+12, 0, 1); D1P(w1, xd, xe, 0,   k+14, 0, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            D1P(w2, xa, xb, 0,   0,    0, 0); D1P(w3, xd, xe, 0,   0,    0, 0);
            aa0 = v_f32_mac_x2_b(ba0, sc.v1, sc.v3, aa0, 0);
            ab0 = v_f32_mac_x2_b(bb0, sc.v2, sc.v4, ab0, 0);
        }

        int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        float64_pair_t ra = {aa0.v1 * sd, aa0.v2 * sd}, rb = {ab0.v1 * sd, ab0.v2 * sd};
        int5 oc = {n0, js0, ts0, 0, 0};
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
        oc[0] = n0 + 128; v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
    }
}
