// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Per-Row-Scale FP8 NVFP4 MoE Gate+Up+SwiGLU (m4 queue: cnt == 3 or 4).
// Eliminates 4x x_sc loads + 16x F32 scale multiplies inside the 160-iter K-loop; folds x_sc[t] once at epilogue!
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define F8U_UNPACK(WW, LO, HI) do { \
    const char256 ws_ = *((char256*)&(WW)); \
    const char256 w4_ = ws_ << 4; \
    const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
    const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
    (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

static inline float64 f8u_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline minifloat256 f8u_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

__local__ float64 f8m4r_acc[16];

void main(tensor x_f8, tensor x_sc, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor act_f8, tensor act_sc)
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
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        const float64 z64 = 0.0f;
        for (int i = 0; i < 16; ++i) f8m4r_acc[i] = z64;

        const int t0 = ts_arr[0], t1 = ts_arr[1], t2 = ts_arr[2], t3 = ts_arr[3];
        int5 xc = {0, t0, 0, 0, 0};
        xc[0] = 0;
        xc[1] = t0; minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t1; minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t2; minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t3; minifloat256 x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[0] = 1;
        xc[1] = t0; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t2; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
        xc[1] = t3; minifloat256 x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));

#define F4UR_W4(WW, RN, KN) do { \
    uchar256 lo_, hi_; F8U_UNPACK((WW), lo_, hi_); \
    wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
    xc[0] = (KN); xc[1] = t0; x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
    xc[1] = t1; x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
    xc[1] = t2; x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0); \
    xc[1] = t3; x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
    xc[0] = (KN) + 1; xc[1] = t0; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
    xc[1] = t1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
    xc[1] = t2; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0); \
    xc[1] = t3; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
} while (0)

#define F4UR_FOLD(Q, BB) do { \
    f8m4r_acc[(Q)*4+0] = v_f32_mac_b((BB).v1, sc.v1, f8m4r_acc[(Q)*4+0]); \
    f8m4r_acc[(Q)*4+1] = v_f32_mac_b((BB).v2, sc.v2, f8m4r_acc[(Q)*4+1]); \
    f8m4r_acc[(Q)*4+2] = v_f32_mac_b((BB).v3, sc.v3, f8m4r_acc[(Q)*4+2]); \
    f8m4r_acc[(Q)*4+3] = v_f32_mac_b((BB).v4, sc.v4, f8m4r_acc[(Q)*4+3]); \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int h = 0; h < 2; ++h) {
                const int r = (kb << 3) + (h << 2);
                const int k = r << 1;
                F4UR_W4(w0, r + 4, k + 2);
                F4UR_W4(w1, r + 5, k + 4);
                F4UR_W4(w2, r + 6, k + 6);
                F4UR_W4(w3, r + 7, k + 8);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            F4UR_FOLD(0, b0); F4UR_FOLD(1, b1); F4UR_FOLD(2, b2); F4UR_FOLD(3, b3);
        }
        {
            const int kb = NB - 1;
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 8; ++s) {
                const int r = (kb << 3) + s, k = r << 1;
                wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                uchar256 lo_, hi_; F8U_UNPACK(ww, lo_, hi_);
                xc[0] = k;
                xc[1] = t0; x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t1; x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t2; x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t3; x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0);
                xc[0] = k + 1;
                xc[1] = t0; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t2; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                xc[1] = t3; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
                b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            F4UR_FOLD(0, b0); F4UR_FOLD(1, b1); F4UR_FOLD(2, b2); F4UR_FOLD(3, b3);
        }

        int5 gc = {0, e, 0, 0, 0}; const float64 sg0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        gc[0] = 1; const float64 su0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        const uint64 lanes = read_lane_id_4b_b();
        const uint64 l8 = lanes & 7u, g1 = (lanes & 8u) << 2;
        const uint64 c4u = ((l8 ^ 4u) | g1 | 0x80u) * 0x01010101u;
        const uint64 c2u = ((l8 ^ 2u) | g1 | 0x80u) * 0x01010101u;
        const uint64 c1u = ((l8 ^ 1u) | g1 | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);
        const int64 ilanes = (int64)lanes;

        #pragma loop_unroll(1)
        for (int q = 0; q < cnt; ++q) {
            int5 scc = {0, ts_arr[q], 0, 0, 0};
            const float64 xs = v_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
            const float64 sg = sg0 * xs, su = su0 * xs;
            const float64 gv1 = f8u_bf16r(f8m4r_acc[q*4+0] * sg), gv2 = f8u_bf16r(f8m4r_acc[q*4+2] * sg);
            const float64 uv1 = f8u_bf16r(f8m4r_acc[q*4+1] * su), uv2 = f8u_bf16r(f8m4r_acc[q*4+3] * su);
            const float64 y1 = (gv1 * ink_sigmoid(gv1)) * uv1, y2 = (gv2 * ink_sigmoid(gv2)) * uv2;
            float64 m = v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, c4, 0, m));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, c2, 0, m));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, c1, 0, m));
            const float64 scv = (m + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
            float64_pair_t qr = {y1 * inv, y2 * inv};
            int5 oc = {0, grp, js_arr[q], ts_arr[q], 0};
            v_f8_st_tnsr(oc, act_f8, f8u_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr)));
            const float64 sw = v_f32_mov_group_b(scv, 0xffffffff, 63, 0);
            const float64 p  = v_f32_sel_eq_i32_b(ilanes & 1, 1, sw, scv);
            const float64 d1 = v_f32_mov_dual_group_all_b(p, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 d2 = v_f32_mov_dual_group_all_b(p, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            const float64 d3 = v_f32_mov_dual_group_all_b(p, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
            float64 rr = v_f32_sel_eq_i32_b(ilanes >> 1, 1, d1, p);
            rr = v_f32_sel_eq_i32_b(ilanes >> 1, 2, d2, rr);
            rr = v_f32_sel_eq_i32_b(ilanes >> 1, 3, d3, rr);
            v_f32_st_tnsr(oc, act_sc, rr);
        }
    }
}
