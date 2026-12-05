// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill MXFP8 NVFP4 MoE Down Projection (m1 queue: cnt == 1).
// Index space: [24] (24 TPCs). Params: none.

#define F8D_UNPACK(WW, LO, HI) do { \
    const char256 ws_ = *((char256*)&(WW)); \
    const char256 w4_ = ws_ << 4; \
    const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
    const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
    (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

void main(tensor act_f8, tensor act_sc, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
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

        int5 xc0 = {0, 0, js0, ts0, 0};
        float256 a0 = {0};
        xc0[0] = 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
        xc0[0] = 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
        xc0[0] = 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
        xc0[0] = 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));

#define F1DP(WA, WB, X0, X1, X2, X3, RA, RB, KN, DW, DX, SKG) do { \
    uchar256 la_, ha_, lb_, hb_; F8D_UNPACK((WA), la_, ha_); F8D_UNPACK((WB), lb_, hb_); \
    if (DW) { wc[1] = (RA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); wc[1] = (RB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    b0a = v_f8_mac_acc32_b(*((minifloat256*)&la_), (X0), b0a, 0); \
    b0b = v_f8_mac_acc32_b(*((minifloat256*)&ha_), (X1), b0b, 0); \
    if (DX) { if (SKG) xc0[1] = (KN) >> 7; const int kl_ = (KN) & 127; xc0[0] = kl_+0; (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); xc0[0] = kl_+1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
    b0a = v_f8_mac_acc32_b(*((minifloat256*)&lb_), (X2), b0a, 0); \
    b0b = v_f8_mac_acc32_b(*((minifloat256*)&hb_), (X3), b0b, 0); \
    if (DX) { const int kl_ = (KN) & 127; xc0[0] = kl_+2; (X2) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); xc0[0] = kl_+3; (X3) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            xc0[1] = kb >> 3;
            float256 b0a = {0}, b0b = {0};
            xc0[0] = kb & 7; const float64 gs = v_f32_ld_g((__global__ float*)gen_addr(xc0, act_sc));
            F1DP(w0, w1, xa, xb, xd, xe, r+4,  r+5,  k+4,  1, 1, 0);
            F1DP(w2, w3, xa, xb, xd, xe, r+6,  r+7,  k+8,  1, 1, 0);
            F1DP(w0, w1, xa, xb, xd, xe, r+8,  r+9,  k+12, 1, 1, 0);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            F1DP(w2, w3, xa, xb, xd, xe, r+10, r+11, k+16, 1, 1, 1);
            a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1 * gs, a0.v1);
            a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2 * gs, a0.v2);
            a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3 * gs, a0.v3);
            a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4 * gs, a0.v4);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            xc0[1] = kb >> 3;
            float256 b0a = {0}, b0b = {0};
            xc0[0] = kb & 7; const float64 gs = v_f32_ld_g((__global__ float*)gen_addr(xc0, act_sc));
            F1DP(w0, w1, xa, xb, xd, xe, r+4, r+5, k+4,  1, 1, 0);
            F1DP(w2, w3, xa, xb, xd, xe, r+6, r+7, k+8,  1, 1, 0);
            F1DP(w0, w1, xa, xb, xd, xe, 0,   0,   k+12, 0, 1, 0);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            F1DP(w2, w3, xa, xb, xd, xe, 0,   0,   0,    0, 0, 0);
            a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1 * gs, a0.v1);
            a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2 * gs, a0.v2);
            a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3 * gs, a0.v3);
            a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4 * gs, a0.v4);
        }

        int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        float64_pair_t ra = {a0.v1 * sd, a0.v3 * sd}, rb = {a0.v2 * sd, a0.v4 * sd};
        int5 oc = {n0, js0, ts0, 0, 0};
        v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
        oc[0] = n0 + 128; v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
    }
}
