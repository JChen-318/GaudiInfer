// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill Bit-Exact BF16 NVFP4 MoE Gate+Up+SwiGLU (m2 queue: cnt == 2).
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define U4_NVF4_UNPACK(WW, LO, HI) do { \
    const char256 ws_ = *((char256*)&(WW)); \
    const char256 w4_ = ws_ << 4; \
    const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
    const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
    (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

static inline float64 u4_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

__local__ float128 u4m2_acc[4];

void main(tensor x, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor act)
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
    int ts_arr[2], js_arr[2];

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

        for (int q = 0; q < 2; ++q) {
            int5 tc = {k0 + q, u, 0, 0, 0};
            ts_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            js_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
        }
        const int n0 = grp << 8;
        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        float128 ag0 = {0}, au0 = {0}, ag1 = {0}, au1 = {0};
        const int t0 = ts_arr[0], t1 = ts_arr[1];
        int5 xc = {0, t0, 0, 0, 0};
        xc[0] = 0; xc[1] = t0; bfloat128 x0a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[1] = t1; bfloat128 x1a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 1; xc[1] = t0; bfloat128 x0b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[1] = t1; bfloat128 x1b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define U2P(WW, RN, KN, DW, DX) do { \
    uchar256 lo_, hi_; U4_NVF4_UNPACK((WW), lo_, hi_); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
    bg0 = v_bf16_mac_acc32_b(pl_.v1, x0a, bg0, 0); bu0 = v_bf16_mac_acc32_b(pl_.v2, x0a, bu0, 0); \
    bg1 = v_bf16_mac_acc32_b(pl_.v1, x1a, bg1, 0); bu1 = v_bf16_mac_acc32_b(pl_.v2, x1a, bu1, 0); \
    if (DX) { xc[0] = (KN); xc[1] = t0; x0a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); xc[1] = t1; x1a = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
    bg0 = v_bf16_mac_acc32_b(ph_.v1, x0b, bg0, 0); bu0 = v_bf16_mac_acc32_b(ph_.v2, x0b, bu0, 0); \
    bg1 = v_bf16_mac_acc32_b(ph_.v1, x1b, bg1, 0); bu1 = v_bf16_mac_acc32_b(ph_.v2, x1b, bu1, 0); \
    if (DX) { xc[0] = (KN)+1; xc[1] = t0; x0b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); xc[1] = t1; x1b = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0};
            U2P(w0, r+4,  k+2,  1, 1); U2P(w1, r+5,  k+4,  1, 1);
            U2P(w2, r+6,  k+6,  1, 1); U2P(w3, r+7,  k+8,  1, 1);
            U2P(w0, r+8,  k+10, 1, 1); U2P(w1, r+9,  k+12, 1, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            U2P(w2, r+10, k+14, 1, 1); U2P(w3, r+11, k+16, 1, 1);
            ag0 = v_f32_mac_x2_b(bg0, sc.v1, sc.v3, ag0, 0); au0 = v_f32_mac_x2_b(bu0, sc.v2, sc.v4, au0, 0);
            ag1 = v_f32_mac_x2_b(bg1, sc.v1, sc.v3, ag1, 0); au1 = v_f32_mac_x2_b(bu1, sc.v2, sc.v4, au1, 0);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0};
            U2P(w0, r+4, k+2,  1, 1); U2P(w1, r+5, k+4,  1, 1);
            U2P(w2, r+6, k+6,  1, 1); U2P(w3, r+7, k+8,  1, 1);
            U2P(w0, 0,   k+10, 0, 1); U2P(w1, 0,   k+12, 0, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            U2P(w2, 0,   k+14, 0, 1); U2P(w3, 0,   0,    0, 0);
            ag0 = v_f32_mac_x2_b(bg0, sc.v1, sc.v3, ag0, 0); au0 = v_f32_mac_x2_b(bu0, sc.v2, sc.v4, au0, 0);
            ag1 = v_f32_mac_x2_b(bg1, sc.v1, sc.v3, ag1, 0); au1 = v_f32_mac_x2_b(bu1, sc.v2, sc.v4, au1, 0);
        }

        u4m2_acc[0] = ag0; u4m2_acc[1] = au0; u4m2_acc[2] = ag1; u4m2_acc[3] = au1;
        int5 gc = {0, e, 0, 0, 0}; const float64 sg = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        gc[0] = 1; const float64 su = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        #pragma loop_unroll(1)
        for (int q = 0; q < 2; ++q) {
            const float128 ga = u4m2_acc[q*2], ua = u4m2_acc[q*2+1];
            const float64 gv1 = u4_bf16r(ga.v1 * sg), gv2 = u4_bf16r(ga.v2 * sg);
            const float64 uv1 = u4_bf16r(ua.v1 * su), uv2 = u4_bf16r(ua.v2 * su);
            float64_pair_t rr = {(gv1 * ink_sigmoid(gv1)) * uv1, (gv2 * ink_sigmoid(gv2)) * uv2};
            int5 oc = {grp << 7, js_arr[q], ts_arr[q], 0, 0};
            v_bf16_st_tnsr(oc, act, v_convert_f32_to_bf16_all_b(rr));
        }
    }
}
