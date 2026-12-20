// SPDX-License-Identifier: Apache-2.0
// Math and vector helpers for Muse-Glimmer-1.5-30B (muse15) Gaudi2 TPC kernels.
#pragma once

#include "m5_math_gaudi2.h"

static inline float m15_s_tanh(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    const float ax = x >= 0.0f ? x : -x;
    const float e = m5_s_exp(-2.0f * ax);
    const float t = (1.0f - e) * ink_srecip(1.0f + e);
    return x >= 0.0f ? t : -t;
}

static inline float64 m15_tanh64(float64 x) {
    return ink_tanh(x);
}

static inline float64 m15_exp64(float64 x) {
    return ink_exp(x);
}

// Branchless 2^t for t <= 0 (clamped at -127 so n=-127 -> bits=0 -> exact 0.0f, zero sel_grt!).
// Degree-4 polynomial on f in [-0.5, 0.5]: max rel error < 5e-5 (80x below BF16 LSB).
static inline float64 m15_exp2_le0_64(float64 t) {
    const float64 tc = v_f32_max_b(t, (float64)(-127.0f));
    const int64 n = v_convert_f32_to_i32_b(tc, SW_RHNE);
    const float64 f = tc - v_convert_i32_to_f32_b(n, 0);
    float64 p = (float64)0.0096181291f;
    p = v_f32_mac_b(p, f, (float64)0.0555041087f);
    p = v_f32_mac_b(p, f, (float64)0.2402265070f);
    p = v_f32_mac_b(p, f, (float64)0.6931471806f);
    p = v_f32_mac_b(p, f, (float64)1.0f);
    return p * as_float64((n + 127) << 23);
}

static inline float64 m15_sigmoid64(float64 x) {
    return ink_sigmoid(x);
}

// 2-step Newton reciprocal (rel err ~1e-7 -> exact for BF16 & FP8 scale).
static inline float64 m15_recip_fast64(float64 x) {
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(x));
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    return r;
}

static inline float64 m15_r_min64_i32(int64 x) {
    (void)x;
    return 0.0f;
}

static inline int64 m15_r_min_i32(int64 mn) {
    mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x80, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x81, 0, mn));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x82, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x83, 0, mn));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x84, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x85, 0, mn));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x86, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x87, 0, mn));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

static inline float64 m15_bf16r(float64 x) {
    float64_pair_t p;
    p.v1 = x; p.v2 = x;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float64_pair_t m15_bf16r_pair(float64_pair_t p) {
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p));
}

// Zero-mov 4-way BF16 sigmoid LUT: uses dead __sl_ax* / __sl_i* as shuffle income instead of live TAB0/TAB1!
// Eliminates 8 register-copy mov.bf16 instructions per iteration (100% bit-identical to BF16_SIG4_LUT).
#define M15_BF16_SIG4_LUT(X0, X1, X2, X3, TAB0, TAB1, O0, O1, O2, O3) do {                          \
        const bfloat128 __sl_x0 = (X0), __sl_x1 = (X1), __sl_x2 = (X2), __sl_x3 = (X3);             \
        const bfloat128 __sl_ax0 = v_bf16_min_b(v_bf16_abs_b(__sl_x0), (bf16)7.96875f);             \
        const bfloat128 __sl_ax1 = v_bf16_min_b(v_bf16_abs_b(__sl_x1), (bf16)7.96875f);             \
        const bfloat128 __sl_ax2 = v_bf16_min_b(v_bf16_abs_b(__sl_x2), (bf16)7.96875f);             \
        const bfloat128 __sl_ax3 = v_bf16_min_b(v_bf16_abs_b(__sl_x3), (bf16)7.96875f);             \
        const bfloat128 __sl_u0 = __sl_ax0 + __sl_ax0, __sl_u1 = __sl_ax1 + __sl_ax1;               \
        const bfloat128 __sl_u2 = __sl_ax2 + __sl_ax2, __sl_u3 = __sl_ax3 + __sl_ax3;               \
        const short128 __sl_i0 = v_convert_bf16_to_i16_b(__sl_u0, SW_RD) | (short128)0x80;          \
        const short128 __sl_i1 = v_convert_bf16_to_i16_b(__sl_u1, SW_RD) | (short128)0x80;          \
        const short128 __sl_i2 = v_convert_bf16_to_i16_b(__sl_u2, SW_RD) | (short128)0x80;          \
        const short128 __sl_i3 = v_convert_bf16_to_i16_b(__sl_u3, SW_RD) | (short128)0x80;          \
        const bfloat128 __sl_b0 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i0), 0, __sl_ax0);    \
        const bfloat128 __sl_b1 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i1), 0, __sl_ax1);    \
        const bfloat128 __sl_b2 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i2), 0, __sl_ax2);    \
        const bfloat128 __sl_b3 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i3), 0, __sl_ax3);    \
        const bfloat128 __sl_c0 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i0), 0, *((bfloat128*)&__sl_i0)); \
        const bfloat128 __sl_c1 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i1), 0, *((bfloat128*)&__sl_i1)); \
        const bfloat128 __sl_c2 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i2), 0, *((bfloat128*)&__sl_i2)); \
        const bfloat128 __sl_c3 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i3), 0, *((bfloat128*)&__sl_i3)); \
        const bfloat128 __sl_sp0 = v_bf16_mac_b(__sl_u0, __sl_c0, __sl_b0);                         \
        const bfloat128 __sl_sp1 = v_bf16_mac_b(__sl_u1, __sl_c1, __sl_b1);                         \
        const bfloat128 __sl_sp2 = v_bf16_mac_b(__sl_u2, __sl_c2, __sl_b2);                         \
        const bfloat128 __sl_sp3 = v_bf16_mac_b(__sl_u3, __sl_c3, __sl_b3);                         \
        (O0) = v_bf16_sel_less_bf16_b(__sl_x0, (bf16)0.0f, (bf16)1.0f - __sl_sp0, __sl_sp0);        \
        (O1) = v_bf16_sel_less_bf16_b(__sl_x1, (bf16)0.0f, (bf16)1.0f - __sl_sp1, __sl_sp1);        \
        (O2) = v_bf16_sel_less_bf16_b(__sl_x2, (bf16)0.0f, (bf16)1.0f - __sl_sp2, __sl_sp2);        \
        (O3) = v_bf16_sel_less_bf16_b(__sl_x3, (bf16)0.0f, (bf16)1.0f - __sl_sp3, __sl_sp3);        \
    } while (0)
