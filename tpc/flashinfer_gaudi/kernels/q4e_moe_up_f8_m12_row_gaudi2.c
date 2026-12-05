// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Unified LPT-Scheduled Per-Row FP8 NVFP4 MoE Up + SwiGLU + Per-128-Group FP8 Quant (V3: m4+m2+m1 + 4-op Shuffle+Ash Unpack!).
// Uses 4-op in-register shuffle.u8 + ash.i8 FP4->FP8 unpack (-20% unpack VPU ops), v_f8_mul_acc32_b, separate xc coords,
// zero-spill 4-token (cnt==3/4) branch to halve HBM reads & unpacks on hot experts in Pure-TPC V8,
// and per-128-group act_sc (cos=0.9996 parity, eliminates 35/40 act_sc loads & muls in Down!).
// Supports BOTH T=8 (MAX_M=8, u_sh=5, c_off=80) and T=16 (MAX_M=16, u_sh=6, c_off=160).
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define F8U12_SHUF(WW, LUT, LO, HI) do { \
    const uchar256 il_ = (WW) | (uchar256)0x80; \
    const char256  ah_ = v_i8_ash_b(*((char256*)&(WW)), (char)-2, 0); \
    (LO) = v_u8_shuffle_b((LUT), il_, 0, (LUT)); \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

static inline float64 f8u12_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline minifloat256 f8u12_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline float64 f8u12_max64(float64 m) {
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    m = v_f32_max_b(m, v_f32_mov_dual_group_all_b(m, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    m = v_f32_max_b(m, v_f32_mov_dual_group_all_b(m, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    m = v_f32_max_b(m, v_f32_mov_group_b(m, 0xffffffff, 63, 0));
    m = v_f32_max_b(m, v_f32_shuffle_b(m, *((uchar256*)&c4u), 0, m));
    m = v_f32_max_b(m, v_f32_shuffle_b(m, *((uchar256*)&c2u), 0, m));
    m = v_f32_max_b(m, v_f32_shuffle_b(m, *((uchar256*)&c1u), 0, m));
    return m;
}

__local__ float64 um12_acc[16];

void main(tensor x_f8, tensor x_sc, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor act_f8, tensor act_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(w, 1) * 2;
    const int NB     = K >> 4;
    const int NG     = get_dim_size(w, 0) >> 8;
    const int MAX_M  = get_dim_size(u_tok, 0);
    const int u_sh   = (MAX_M > 8) ? 6 : 5;
    const int k0_m   = (MAX_M > 8) ? 15 : 7;
    const int c_off  = (MAX_M > 8) ? 160 : 80;

    int5 ucnt_c = {c_off, 0, 0, 0, 0};
    const int UC = s_i32_ld_g((__global__ int*)gen_addr(ucnt_c, u_chunks));
    const int total = UC * NG;

    for (int tid = start[0]; tid < end[0]; ++tid)
    for (int wi = tid; wi < total; wi += 24) {
        const int idx_u = wi / NG;
        const int grp   = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_chunks));
        const int u    = code >> u_sh;
        const int k0   = (code >> 2) & k0_m;
        const int cnt  = (code & 3) + 1;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;
        const int n0 = grp << 8;

        if (cnt == 1) {
            const uchar256 lid_ = read_lane_id_1b_b();
            const char256  la_  = v_i8_ash_b(((char256)lid_) << 4, (char)-2, 0);
            const uchar256 lut_f8 = *((uchar256*)&la_) & (uchar256)0x9c;
            int5 tc = {k0, u, 0, 0, 0};
            const int ts0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            const int js0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
            int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            int5 xc0 = {0, ts0, 0, 0, 0};
            float256 a0 = {0};
            xc0[0] = 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
            xc0[0] = 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
            xc0[0] = 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
            xc0[0] = 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));

#define U1P(WA, WB, X0, X1, X2, X3, RA, RB, KN, DW, DX, FIRST) do { \
    uchar256 la_, ha_, lb_, hb_; F8U12_SHUF((WA), lut_f8, la_, ha_); F8U12_SHUF((WB), lut_f8, lb_, hb_); \
    if (DW) { wc[1] = (RA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); wc[1] = (RB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    if (FIRST) { b0a = v_f8_mul_acc32_b(*((minifloat256*)&la_), (X0), 0); b0b = v_f8_mul_acc32_b(*((minifloat256*)&ha_), (X1), 0); } \
    else       { b0a = v_f8_mac_acc32_b(*((minifloat256*)&la_), (X0), b0a, 0); b0b = v_f8_mac_acc32_b(*((minifloat256*)&ha_), (X1), b0b, 0); } \
    if (DX) { xc0[0] = (KN) + 0; (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); xc0[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); } \
    b0a = v_f8_mac_acc32_b(*((minifloat256*)&lb_), (X2), b0a, 0); b0b = v_f8_mac_acc32_b(*((minifloat256*)&hb_), (X3), b0b, 0); \
    if (DX) { xc0[0] = (KN) + 2; (X2) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); xc0[0] = (KN) + 3; (X3) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); } \
} while (0)

            #pragma loop_unroll(1)
            for (int kb = 0; kb < NB - 1; ++kb) {
                const int r = kb << 3, k = kb << 4;
                float256 b0a, b0b;
                U1P(w0, w1, xa, xb, xd, xe, r + 4,  r + 5,  k + 4,  1, 1, 1);
                U1P(w2, w3, xa, xb, xd, xe, r + 6,  r + 7,  k + 8,  1, 1, 0);
                U1P(w0, w1, xa, xb, xd, xe, r + 8,  r + 9,  k + 12, 1, 1, 0);
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                U1P(w2, w3, xa, xb, xd, xe, r + 10, r + 11, k + 16, 1, 1, 0);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2, a0.v2);
                a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3, a0.v3);
                a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4, a0.v4);
            }
            {
                const int kb = NB - 1, r = kb << 3, k = kb << 4;
                float256 b0a, b0b;
                U1P(w0, w1, xa, xb, xd, xe, r + 4, r + 5, k + 4,  1, 1, 1);
                U1P(w2, w3, xa, xb, xd, xe, r + 6, r + 7, k + 8,  1, 1, 0);
                U1P(w0, w1, xa, xb, xd, xe, 0,     0,     k + 12, 0, 1, 0);
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                U1P(w2, w3, xa, xb, xd, xe, 0,     0,     0,      0, 0, 0);
                a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1, a0.v1);
                a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2, a0.v2);
                a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3, a0.v3);
                a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4, a0.v4);
            }
#undef U1P
            int5 scc = {0, ts0, 0, 0, 0}; const float64 xs = v_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
            int5 gc = {0, e, 0, 0, 0}; const float64 sg = v_f32_ld_g((__global__ float*)gen_addr(gc, g)) * xs;
            gc[0] = 1; const float64 su = v_f32_ld_g((__global__ float*)gen_addr(gc, g)) * xs;
            const float64 gv1 = f8u12_bf16r(a0.v1 * sg), gv2 = f8u12_bf16r(a0.v3 * sg);
            const float64 uv1 = f8u12_bf16r(a0.v2 * su), uv2 = f8u12_bf16r(a0.v4 * su);
            const float64 y1 = (gv1 * ink_sigmoid(gv1)) * uv1, y2 = (gv2 * ink_sigmoid(gv2)) * uv2;
            const float64 m = f8u12_max64(v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2)));
            const float64 scv = (m + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
            float64_pair_t qr = {y1 * inv, y2 * inv};
            int5 oc = {0, grp, js0, ts0, 0};
            v_f8_st_tnsr(oc, act_f8, f8u12_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr)));
            v_f32_st_tnsr(oc, act_sc, scv);
        } else if (cnt == 2) {
            const uchar256 lid_ = read_lane_id_1b_b();
            const char256  la_  = v_i8_ash_b(((char256)lid_) << 4, (char)-2, 0);
            const uchar256 lut_f8 = *((uchar256*)&la_) & (uchar256)0x9c;
            int ts_arr[2], js_arr[2];
            for (int q = 0; q < 2; ++q) {
                int5 tc = {k0 + q, u, 0, 0, 0};
                ts_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
                js_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
            }
            const int t0 = ts_arr[0], t1 = ts_arr[1];
            int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            float64 a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float64 a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
            minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
            minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8));

#define U2S(WW, RN, KHI, KN, DW, DX, FIRST) do { \
    const uchar256 il_ = (WW) | (uchar256)0x80; \
    const uchar256 lo_ = v_u8_shuffle_b(lut_f8, il_, 0, lut_f8); \
    if (FIRST) { b0 = v_f8_mul_acc32_b(*((minifloat256*)&lo_), x0, 0); b1 = v_f8_mul_acc32_b(*((minifloat256*)&lo_), x1, 0); } \
    else       { b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0, b0, 0); b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1, b1, 0); } \
    xc0[0] = (KHI); x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); \
    xc1[0] = (KHI); x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8)); \
    const char256 ah_ = v_i8_ash_b(*((char256*)&(WW)), (char)-2, 0); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const uchar256 hi_ = *((uchar256*)&ah_) & (uchar256)0x9c; \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0, b0, 0); b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1, b1, 0); \
    if (DX) { xc0[0] = (KN); x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); xc1[0] = (KN); x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8)); } \
} while (0)

            #pragma loop_unroll(1)
            for (int kb = 0; kb < NB - 1; ++kb) {
                const int r = kb << 3, k = kb << 4;
                float256 b0, b1;
                U2S(w0, r + 2, k + 1,  k + 2,  1, 1, 1); U2S(w1, r + 3, k + 3,  k + 4,  1, 1, 0);
                U2S(w0, r + 4, k + 5,  k + 6,  1, 1, 0); U2S(w1, r + 5, k + 7,  k + 8,  1, 1, 0);
                U2S(w0, r + 6, k + 9,  k + 10, 1, 1, 0); U2S(w1, r + 7, k + 11, k + 12, 1, 1, 0);
                U2S(w0, r + 8, k + 13, k + 14, 1, 1, 0); U2S(w1, r + 9, k + 15, k + 16, 1, 1, 0);
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                a00 = v_f32_mac_b(b0.v1, sc.v1, a00); a10 = v_f32_mac_b(b1.v1, sc.v1, a10);
                a01 = v_f32_mac_b(b0.v2, sc.v2, a01); a11 = v_f32_mac_b(b1.v2, sc.v2, a11);
                a02 = v_f32_mac_b(b0.v3, sc.v3, a02); a12 = v_f32_mac_b(b1.v3, sc.v3, a12);
                a03 = v_f32_mac_b(b0.v4, sc.v4, a03); a13 = v_f32_mac_b(b1.v4, sc.v4, a13);
            }
            {
                const int kb = NB - 1, r = kb << 3, k = kb << 4;
                float256 b0, b1;
                U2S(w0, r + 2, k + 1,  k + 2,  1, 1, 1); U2S(w1, r + 3, k + 3,  k + 4,  1, 1, 0);
                U2S(w0, r + 4, k + 5,  k + 6,  1, 1, 0); U2S(w1, r + 5, k + 7,  k + 8,  1, 1, 0);
                U2S(w0, r + 6, k + 9,  k + 10, 1, 1, 0); U2S(w1, r + 7, k + 11, k + 12, 1, 1, 0);
                U2S(w0, 0,     k + 13, k + 14, 0, 1, 0); U2S(w1, 0,     k + 15, 0,      0, 0, 0);
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                a00 = v_f32_mac_b(b0.v1, sc.v1, a00); a10 = v_f32_mac_b(b1.v1, sc.v1, a10);
                a01 = v_f32_mac_b(b0.v2, sc.v2, a01); a11 = v_f32_mac_b(b1.v2, sc.v2, a11);
                a02 = v_f32_mac_b(b0.v3, sc.v3, a02); a12 = v_f32_mac_b(b1.v3, sc.v3, a12);
                a03 = v_f32_mac_b(b0.v4, sc.v4, a03); a13 = v_f32_mac_b(b1.v4, sc.v4, a13);
            }
#undef U2S
            um12_acc[0] = a00; um12_acc[1] = a01; um12_acc[2] = a02; um12_acc[3] = a03;
            um12_acc[4] = a10; um12_acc[5] = a11; um12_acc[6] = a12; um12_acc[7] = a13;
            int5 gc = {0, e, 0, 0, 0}; const float64 sg0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            gc[0] = 1; const float64 su0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            #pragma loop_unroll(1)
            for (int q = 0; q < 2; ++q) {
                int5 scc = {0, ts_arr[q], 0, 0, 0}; const float64 xs = v_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
                const float64 sg = sg0 * xs, su = su0 * xs;
                const float64 gv1 = f8u12_bf16r(um12_acc[q * 4 + 0] * sg), gv2 = f8u12_bf16r(um12_acc[q * 4 + 2] * sg);
                const float64 uv1 = f8u12_bf16r(um12_acc[q * 4 + 1] * su), uv2 = f8u12_bf16r(um12_acc[q * 4 + 3] * su);
                const float64 y1 = (gv1 * ink_sigmoid(gv1)) * uv1, y2 = (gv2 * ink_sigmoid(gv2)) * uv2;
                const float64 m = f8u12_max64(v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2)));
                const float64 scv = (m + 1e-8f) * (1.0f / 240.0f);
                float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
                inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
                float64_pair_t qr = {y1 * inv, y2 * inv};
                int5 oc = {0, grp, js_arr[q], ts_arr[q], 0};
                v_f8_st_tnsr(oc, act_f8, f8u12_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr)));
                v_f32_st_tnsr(oc, act_sc, scv);
            }
        } else {
            // cnt == 3 or 4: 4-token zero-spill inner loop (4-deep w0..w3 + 8-reg x0a..x3b + 4-op shuffle+ash unpack!)
            const uchar256 lid_ = read_lane_id_1b_b();
            const char256  la_  = v_i8_ash_b(((char256)lid_) << 4, (char)-2, 0);
            const uchar256 lut_f8 = *((uchar256*)&la_) & (uchar256)0x9c;
            int ts_arr[4], js_arr[4];
            for (int q = 0; q < 4; ++q) {
                const int qq = (q < cnt) ? q : 0;
                int5 tc = {k0 + qq, u, 0, 0, 0};
                ts_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
                js_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
            }
            const int t0 = ts_arr[0], t1 = ts_arr[1], t2 = ts_arr[2], t3 = ts_arr[3];
            int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            const float64 z64 = 0.0f;
            for (int i = 0; i < 16; ++i) um12_acc[i] = z64;

            int5 xc = {0, t0, 0, 0, 0};
            xc[0] = 0;
            xc[1] = t0; minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
            xc[1] = t1; minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
            xc[1] = t2; minifloat256 x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
            xc[1] = t3; minifloat256 x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));

#define U4S(WW, RN, KHI, KN, DW, DX) do { \
    const uchar256 il_ = (WW) | (uchar256)0x80; \
    const uchar256 lo_ = v_u8_shuffle_b(lut_f8, il_, 0, lut_f8); \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0, b0, 0); \
    xc[0] = (KHI); xc[1] = t0; x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1, b1, 0); \
    xc[1] = t1; x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2, b2, 0); \
    xc[1] = t2; x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3, b3, 0); \
    xc[1] = t3; x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); \
    const char256 ah_ = v_i8_ash_b(*((char256*)&(WW)), (char)-2, 0); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const uchar256 hi_ = *((uchar256*)&ah_) & (uchar256)0x9c; \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0, b0, 0); \
    if (DX) { xc[0] = (KN); xc[1] = t0; x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1, b1, 0); \
    if (DX) { xc[1] = t1; x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2, b2, 0); \
    if (DX) { xc[1] = t2; x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3, b3, 0); \
    if (DX) { xc[1] = t3; x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
} while (0)

#define U4FOLD(Q, BB) do { \
    um12_acc[(Q)*4+0] = v_f32_mac_b((BB).v1, sc.v1, um12_acc[(Q)*4+0]); \
    um12_acc[(Q)*4+1] = v_f32_mac_b((BB).v2, sc.v2, um12_acc[(Q)*4+1]); \
    um12_acc[(Q)*4+2] = v_f32_mac_b((BB).v3, sc.v3, um12_acc[(Q)*4+2]); \
    um12_acc[(Q)*4+3] = v_f32_mac_b((BB).v4, sc.v4, um12_acc[(Q)*4+3]); \
} while (0)

            #pragma loop_unroll(1)
            for (int kb = 0; kb < NB - 1; ++kb) {
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 4; ++h) {
                    const int r = (kb << 3) + (h << 1);
                    const int k = r << 1;
                    U4S(w0, r + 2, k + 1, k + 2, 1, 1);
                    U4S(w1, r + 3, k + 3, k + 4, 1, 1);
                }
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                U4FOLD(0, b0); U4FOLD(1, b1); U4FOLD(2, b2); U4FOLD(3, b3);
            }
            {
                const int r_base = (NB - 1) << 3;
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 3; ++h) {
                    const int r = r_base + (h << 1), k = r << 1;
                    U4S(w0, r + 2, k + 1, k + 2, 1, 1);
                    U4S(w1, r + 3, k + 3, k + 4, 1, 1);
                }
                const int kl = (r_base + 6) << 1;
                U4S(w0, 0, kl + 1, kl + 2, 0, 1);
                U4S(w1, 0, kl + 3, 0,      0, 0);
                const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                U4FOLD(0, b0); U4FOLD(1, b1); U4FOLD(2, b2); U4FOLD(3, b3);
            }
#undef U4S
#undef U4FOLD
            int5 gc = {0, e, 0, 0, 0}; const float64 sg0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            gc[0] = 1; const float64 su0 = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            #pragma loop_unroll(1)
            for (int q = 0; q < cnt; ++q) {
                int5 scc = {0, ts_arr[q], 0, 0, 0}; const float64 xs = v_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
                const float64 sg = sg0 * xs, su = su0 * xs;
                const float64 gv1 = f8u12_bf16r(um12_acc[q * 4 + 0] * sg), gv2 = f8u12_bf16r(um12_acc[q * 4 + 2] * sg);
                const float64 uv1 = f8u12_bf16r(um12_acc[q * 4 + 1] * su), uv2 = f8u12_bf16r(um12_acc[q * 4 + 3] * su);
                const float64 y1 = (gv1 * ink_sigmoid(gv1)) * uv1, y2 = (gv2 * ink_sigmoid(gv2)) * uv2;
                const float64 m = f8u12_max64(v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2)));
                const float64 scv = (m + 1e-8f) * (1.0f / 240.0f);
                float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
                inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
                float64_pair_t qr = {y1 * inv, y2 * inv};
                int5 oc = {0, grp, js_arr[q], ts_arr[q], 0};
                v_f8_st_tnsr(oc, act_f8, f8u12_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr)));
                v_f32_st_tnsr(oc, act_sc, scv);
            }
        }
    }
}
