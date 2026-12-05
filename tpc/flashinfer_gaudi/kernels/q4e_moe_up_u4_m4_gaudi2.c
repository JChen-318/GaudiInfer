// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill Bit-Exact BF16 NVFP4 MoE Gate+Up+SwiGLU (m4 queue: cnt == 3 or 4).
// 100% branchless kb < NB-1 with 2-deep w0..w1 + 4-reg x0..x3 + compact NB-1 epilogue (0 inner-loop spills!).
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

__local__ float128 u4m4_acc[8];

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
    int ts_arr[4], js_arr[4];

    for (int tid = start[0]; tid < end[0]; ++tid)
    for (int wi = tid; wi < total; wi += 24) {
        const int idx_u = wi / NG;
        const int grp = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_chunks));
        const int u   = code >> u_sh;
        const int k0  = (code >> 2) & k0_m;
        const int cnt = (code & 3) + 1;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        for (int q = 0; q < 4; ++q) {
            const int qq = (q < cnt) ? q : 0;
            int5 tc = {k0 + qq, u, 0, 0, 0};
            ts_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            js_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
        }
        const int n0 = grp << 8;
        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        const float128 z128 = {0};
        for (int i = 0; i < 8; ++i) u4m4_acc[i] = z128;

        const int t0 = ts_arr[0], t1 = ts_arr[1], t2 = ts_arr[2], t3 = ts_arr[3];
        int5 xc = {0, t0, 0, 0, 0};
        xc[0] = 0;
        xc[1] = t0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[1] = t1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[1] = t2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[1] = t3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define U4W2(WW, RN, K1, K2) do { \
    uchar256 lo_, hi_; U4_NVF4_UNPACK((WW), lo_, hi_); \
    wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
    bg0 = v_bf16_mac_acc32_b(pl_.v1, x0, bg0, 0); bu0 = v_bf16_mac_acc32_b(pl_.v2, x0, bu0, 0); \
    xc[0] = (K1); xc[1] = t0; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg1 = v_bf16_mac_acc32_b(pl_.v1, x1, bg1, 0); bu1 = v_bf16_mac_acc32_b(pl_.v2, x1, bu1, 0); \
    xc[1] = t1; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg2 = v_bf16_mac_acc32_b(pl_.v1, x2, bg2, 0); bu2 = v_bf16_mac_acc32_b(pl_.v2, x2, bu2, 0); \
    xc[1] = t2; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg3 = v_bf16_mac_acc32_b(pl_.v1, x3, bg3, 0); bu3 = v_bf16_mac_acc32_b(pl_.v2, x3, bu3, 0); \
    xc[1] = t3; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
    bg0 = v_bf16_mac_acc32_b(ph_.v1, x0, bg0, 0); bu0 = v_bf16_mac_acc32_b(ph_.v2, x0, bu0, 0); \
    xc[0] = (K2); xc[1] = t0; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg1 = v_bf16_mac_acc32_b(ph_.v1, x1, bg1, 0); bu1 = v_bf16_mac_acc32_b(ph_.v2, x1, bu1, 0); \
    xc[1] = t1; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg2 = v_bf16_mac_acc32_b(ph_.v1, x2, bg2, 0); bu2 = v_bf16_mac_acc32_b(ph_.v2, x2, bu2, 0); \
    xc[1] = t2; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
    bg3 = v_bf16_mac_acc32_b(ph_.v1, x3, bg3, 0); bu3 = v_bf16_mac_acc32_b(ph_.v2, x3, bu3, 0); \
    xc[1] = t3; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0}, bg2 = {0}, bu2 = {0}, bg3 = {0}, bu3 = {0};
            #pragma loop_unroll(1)
            for (int h = 0; h < 4; ++h) {
                const int r = (kb << 3) + (h << 1);
                const int k = r << 1;
                U4W2(w0, r + 2, k + 1, k + 2);
                U4W2(w1, r + 3, k + 3, k + 4);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            u4m4_acc[0] = v_f32_mac_x2_b(bg0, sc.v1, sc.v3, u4m4_acc[0], 0);
            u4m4_acc[1] = v_f32_mac_x2_b(bu0, sc.v2, sc.v4, u4m4_acc[1], 0);
            u4m4_acc[2] = v_f32_mac_x2_b(bg1, sc.v1, sc.v3, u4m4_acc[2], 0);
            u4m4_acc[3] = v_f32_mac_x2_b(bu1, sc.v2, sc.v4, u4m4_acc[3], 0);
            u4m4_acc[4] = v_f32_mac_x2_b(bg2, sc.v1, sc.v3, u4m4_acc[4], 0);
            u4m4_acc[5] = v_f32_mac_x2_b(bu2, sc.v2, sc.v4, u4m4_acc[5], 0);
            u4m4_acc[6] = v_f32_mac_x2_b(bg3, sc.v1, sc.v3, u4m4_acc[6], 0);
            u4m4_acc[7] = v_f32_mac_x2_b(bu3, sc.v2, sc.v4, u4m4_acc[7], 0);
        }
        {
            const int kb = NB - 1;
            float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0}, bg2 = {0}, bu2 = {0}, bg3 = {0}, bu3 = {0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 8; ++s) {
                const int r = (kb << 3) + s, k = r << 1;
                wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                uchar256 lo_, hi_; U4_NVF4_UNPACK(ww, lo_, hi_);
                const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_));
                xc[0] = k;
                xc[1] = t0; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t1; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t2; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t3; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                bg0 = v_bf16_mac_acc32_b(pl_.v1, x0, bg0, 0); bu0 = v_bf16_mac_acc32_b(pl_.v2, x0, bu0, 0);
                bg1 = v_bf16_mac_acc32_b(pl_.v1, x1, bg1, 0); bu1 = v_bf16_mac_acc32_b(pl_.v2, x1, bu1, 0);
                bg2 = v_bf16_mac_acc32_b(pl_.v1, x2, bg2, 0); bu2 = v_bf16_mac_acc32_b(pl_.v2, x2, bu2, 0);
                bg3 = v_bf16_mac_acc32_b(pl_.v1, x3, bg3, 0); bu3 = v_bf16_mac_acc32_b(pl_.v2, x3, bu3, 0);
                const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_));
                xc[0] = k + 1;
                xc[1] = t0; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t1; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t2; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[1] = t3; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                bg0 = v_bf16_mac_acc32_b(ph_.v1, x0, bg0, 0); bu0 = v_bf16_mac_acc32_b(ph_.v2, x0, bu0, 0);
                bg1 = v_bf16_mac_acc32_b(ph_.v1, x1, bg1, 0); bu1 = v_bf16_mac_acc32_b(ph_.v2, x1, bu1, 0);
                bg2 = v_bf16_mac_acc32_b(ph_.v1, x2, bg2, 0); bu2 = v_bf16_mac_acc32_b(ph_.v2, x2, bu2, 0);
                bg3 = v_bf16_mac_acc32_b(ph_.v1, x3, bg3, 0); bu3 = v_bf16_mac_acc32_b(ph_.v2, x3, bu3, 0);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            u4m4_acc[0] = v_f32_mac_x2_b(bg0, sc.v1, sc.v3, u4m4_acc[0], 0);
            u4m4_acc[1] = v_f32_mac_x2_b(bu0, sc.v2, sc.v4, u4m4_acc[1], 0);
            u4m4_acc[2] = v_f32_mac_x2_b(bg1, sc.v1, sc.v3, u4m4_acc[2], 0);
            u4m4_acc[3] = v_f32_mac_x2_b(bu1, sc.v2, sc.v4, u4m4_acc[3], 0);
            u4m4_acc[4] = v_f32_mac_x2_b(bg2, sc.v1, sc.v3, u4m4_acc[4], 0);
            u4m4_acc[5] = v_f32_mac_x2_b(bu2, sc.v2, sc.v4, u4m4_acc[5], 0);
            u4m4_acc[6] = v_f32_mac_x2_b(bg3, sc.v1, sc.v3, u4m4_acc[6], 0);
            u4m4_acc[7] = v_f32_mac_x2_b(bu3, sc.v2, sc.v4, u4m4_acc[7], 0);
        }

        int5 gc = {0, e, 0, 0, 0}; const float64 sg = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        gc[0] = 1; const float64 su = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        #pragma loop_unroll(1)
        for (int q = 0; q < cnt; ++q) {
            const float128 ga = u4m4_acc[q*2], ua = u4m4_acc[q*2+1];
            const float64 gv1 = u4_bf16r(ga.v1 * sg), gv2 = u4_bf16r(ga.v2 * sg);
            const float64 uv1 = u4_bf16r(ua.v1 * su), uv2 = u4_bf16r(ua.v2 * su);
            float64_pair_t rr = {(gv1 * ink_sigmoid(gv1)) * uv1, (gv2 * ink_sigmoid(gv2)) * uv2};
            int5 oc = {grp << 7, js_arr[q], ts_arr[q], 0, 0};
            v_bf16_st_tnsr(oc, act, v_convert_f32_to_bf16_all_b(rr));
        }
    }
}
