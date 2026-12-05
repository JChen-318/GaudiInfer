// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill Bit-Exact BF16 NVFP4 MoE Down Projection (m2 queue: cnt == 2).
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

        int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
        const int t0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
        const int j0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
        const int t1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
        const int j1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
        const int n0 = grp << 8;

        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        float128 aa0 = {0}, ab0 = {0}, aa1 = {0}, ab1 = {0};
        int5 xc = {0, j0, t0, 0, 0};
        xc[0] = 0; xc[1] = j0; xc[2] = t0; bfloat128 x0a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[1] = j1; xc[2] = t1; bfloat128 x1a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[0] = 1; xc[1] = j0; xc[2] = t0; bfloat128 x0b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));
        xc[1] = j1; xc[2] = t1; bfloat128 x1b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act));

#define D2P(WW, RN, KN, DW, DX) do { \
    uchar256 lo_, hi_; D4_UNPACK((WW), lo_, hi_); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
    ba0 = v_bf16_mac_acc32_b(pl_.v1, x0a, ba0, 0); bb0 = v_bf16_mac_acc32_b(pl_.v2, x0a, bb0, 0); \
    ba1 = v_bf16_mac_acc32_b(pl_.v1, x1a, ba1, 0); bb1 = v_bf16_mac_acc32_b(pl_.v2, x1a, bb1, 0); \
    if (DX) { xc[0] = (KN); xc[1] = j0; xc[2] = t0; x0a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); xc[1] = j1; xc[2] = t1; x1a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
    ba0 = v_bf16_mac_acc32_b(ph_.v1, x0b, ba0, 0); bb0 = v_bf16_mac_acc32_b(ph_.v2, x0b, bb0, 0); \
    ba1 = v_bf16_mac_acc32_b(ph_.v1, x1b, ba1, 0); bb1 = v_bf16_mac_acc32_b(ph_.v2, x1b, bb1, 0); \
    if (DX) { xc[0] = (KN)+1; xc[1] = j0; xc[2] = t0; x0b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); xc[1] = j1; xc[2] = t1; x1b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, act)); } \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            float128 ba0 = {0}, bb0 = {0}, ba1 = {0}, bb1 = {0};
            D2P(w0, r+4,  k+2,  1, 1); D2P(w1, r+5,  k+4,  1, 1);
            D2P(w2, r+6,  k+6,  1, 1); D2P(w3, r+7,  k+8,  1, 1);
            D2P(w0, r+8,  k+10, 1, 1); D2P(w1, r+9,  k+12, 1, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            D2P(w2, r+10, k+14, 1, 1); D2P(w3, r+11, k+16, 1, 1);
            aa0 = v_f32_mac_x2_b(ba0, sc.v1, sc.v3, aa0, 0); ab0 = v_f32_mac_x2_b(bb0, sc.v2, sc.v4, ab0, 0);
            aa1 = v_f32_mac_x2_b(ba1, sc.v1, sc.v3, aa1, 0); ab1 = v_f32_mac_x2_b(bb1, sc.v2, sc.v4, ab1, 0);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            float128 ba0 = {0}, bb0 = {0}, ba1 = {0}, bb1 = {0};
            D2P(w0, r+4, k+2,  1, 1); D2P(w1, r+5, k+4,  1, 1);
            D2P(w2, r+6, k+6,  1, 1); D2P(w3, r+7, k+8,  1, 1);
            D2P(w0, 0,   k+10, 0, 1); D2P(w1, 0,   k+12, 0, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            D2P(w2, 0,   k+14, 0, 1); D2P(w3, 0,   0,    0, 0);
            aa0 = v_f32_mac_x2_b(ba0, sc.v1, sc.v3, aa0, 0); ab0 = v_f32_mac_x2_b(bb0, sc.v2, sc.v4, ab0, 0);
            aa1 = v_f32_mac_x2_b(ba1, sc.v1, sc.v3, aa1, 0); ab1 = v_f32_mac_x2_b(bb1, sc.v2, sc.v4, ab1, 0);
        }

        int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        float64_pair_t r0a = {aa0.v1 * sd, aa0.v2 * sd}, r0b = {ab0.v1 * sd, ab0.v2 * sd};
        int5 oc0 = {n0, j0, t0, 0, 0};
        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a));
        oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b));
        float64_pair_t r1a = {aa1.v1 * sd, aa1.v2 * sd}, r1b = {ab1.v1 * sd, ab1.v2 * sd};
        int5 oc1 = {n0, j1, t1, 0, 0};
        v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a));
        oc1[0] = n0 + 128; v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b));
    }
}
