// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill MXFP8 NVFP4 MoE Down Projection (m2 queue: cnt == 2).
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

        float256 a0 = {0}, a1 = {0};
        int5 xc = {0, 0, j0, t0, 0};
        xc[0] = 0; xc[2] = j0; xc[3] = t0; minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j1; xc[3] = t1; minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = 1; xc[2] = j0; xc[3] = t0; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j1; xc[3] = t1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));

#define F2DP(WW, RN, KN, DW, DX, SKG) do { \
    uchar256 lo_, hi_; F8D_UNPACK((WW), lo_, hi_); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
    if (DX) { if (SKG) xc[1] = (KN) >> 7; xc[0] = (KN) & 127; xc[2] = j0; xc[3] = t0; x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); xc[2] = j1; xc[3] = t1; x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
    if (DX) { xc[0] = ((KN) & 127) + 1; xc[2] = j0; xc[3] = t0; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); xc[2] = j1; xc[3] = t1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); } \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4, kg = kb >> 3;
            xc[1] = kg;
            float256 b0 = {0}, b1 = {0};
            F2DP(w0, r+4, k+2, 1, 1, 0);  F2DP(w1, r+5, k+4, 1, 1, 0);
            F2DP(w2, r+6, k+6, 1, 1, 0);  F2DP(w3, r+7, k+8, 1, 1, 0);
            F2DP(w0, r+8, k+10, 1, 1, 0); F2DP(w1, r+9, k+12, 1, 1, 0);
            xc[0] = kb & 7; xc[2] = j0; xc[3] = t0; const float64 s0 = v_f32_ld_g((__global__ float*)gen_addr(xc, act_sc));
            xc[2] = j1; xc[3] = t1; const float64 s1 = v_f32_ld_g((__global__ float*)gen_addr(xc, act_sc));
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            F2DP(w2, r+10, k+14, 1, 1, 0); F2DP(w3, r+11, k+16, 1, 1, 1);
            a0.v1 = v_f32_mac_b(b0.v1 * s0, sc.v1, a0.v1); a1.v1 = v_f32_mac_b(b1.v1 * s1, sc.v1, a1.v1);
            a0.v2 = v_f32_mac_b(b0.v2 * s0, sc.v2, a0.v2); a1.v2 = v_f32_mac_b(b1.v2 * s1, sc.v2, a1.v2);
            a0.v3 = v_f32_mac_b(b0.v3 * s0, sc.v3, a0.v3); a1.v3 = v_f32_mac_b(b1.v3 * s1, sc.v3, a1.v3);
            a0.v4 = v_f32_mac_b(b0.v4 * s0, sc.v4, a0.v4); a1.v4 = v_f32_mac_b(b1.v4 * s1, sc.v4, a1.v4);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4, kg = kb >> 3;
            xc[1] = kg;
            float256 b0 = {0}, b1 = {0};
            F2DP(w0, r+4, k+2, 1, 1, 0); F2DP(w1, r+5, k+4, 1, 1, 0);
            F2DP(w2, r+6, k+6, 1, 1, 0); F2DP(w3, r+7, k+8, 1, 1, 0);
            F2DP(w0, 0, k+10, 0, 1, 0);  F2DP(w1, 0, k+12, 0, 1, 0);
            xc[0] = kb & 7; xc[2] = j0; xc[3] = t0; const float64 s0 = v_f32_ld_g((__global__ float*)gen_addr(xc, act_sc));
            xc[2] = j1; xc[3] = t1; const float64 s1 = v_f32_ld_g((__global__ float*)gen_addr(xc, act_sc));
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            F2DP(w2, 0, k+14, 0, 1, 0);  F2DP(w3, 0, 0, 0, 0, 0);
            a0.v1 = v_f32_mac_b(b0.v1 * s0, sc.v1, a0.v1); a1.v1 = v_f32_mac_b(b1.v1 * s1, sc.v1, a1.v1);
            a0.v2 = v_f32_mac_b(b0.v2 * s0, sc.v2, a0.v2); a1.v2 = v_f32_mac_b(b1.v2 * s1, sc.v2, a1.v2);
            a0.v3 = v_f32_mac_b(b0.v3 * s0, sc.v3, a0.v3); a1.v3 = v_f32_mac_b(b1.v3 * s1, sc.v3, a1.v3);
            a0.v4 = v_f32_mac_b(b0.v4 * s0, sc.v4, a0.v4); a1.v4 = v_f32_mac_b(b1.v4 * s1, sc.v4, a1.v4);
        }

        int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        float64_pair_t r0a = {a0.v1 * sd, a0.v3 * sd}, r0b = {a0.v2 * sd, a0.v4 * sd};
        int5 oc0 = {n0, j0, t0, 0, 0};
        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a));
        oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b));
        float64_pair_t r1a = {a1.v1 * sd, a1.v3 * sd}, r1b = {a1.v2 * sd, a1.v4 * sd};
        int5 oc1 = {n0, j1, t1, 0, 0};
        v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a));
        oc1[0] = n0 + 128; v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b));
    }
}
