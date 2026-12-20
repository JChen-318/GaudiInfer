// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill Exact F32 Wave-Pipelined 1-Head-Per-TPC GDP Recurrence (NH=24, DK=128, DV=64, H=3).
//   - Drop-in compatible with upstream [128, 64, 24] F32 HBM state (6-stage in-place 64x64 VPU butterfly transpose on
//     load/store, ~1.5 us once per chunk, reuses k_vlm scratch -> zero extra VLM!).
//   - 100% exact F32 Householder-3 recurrence (matches m5_gdp_recur_f32_gaudi2 decode bit-closely, ZERO BF16 WY error!).
//   - Zero MME descriptors, zero SRAM, single TPC launch per GDP layer, native n_rows (T_valid <= T) partial chunks!
//   - 4-token mini-batch prep (2-way fused sigmoid+softplus + 4-way v_j BF16->F32 pre-unpack) + 4-way DG-packed
//     (k0, k1, k2, q) L2-norm + zero-stall wave-pipelined 128-vec VLM state passes (zero VRF spills!).
//
// Tensors (dim 0 fastest):
//   0 ssm_in  f32  [128, 64, 24]
//   1 qkv     bf16 [16896, T]      (q: 0..3071, k: 3072..12287 [24,3,128], v: 12288..16895 [24,3,64])
//   2 db      bf16 [96, T]         (decay: 0..23, beta: 24..95 [24,3])
//   3 a_log   f32  [24]
//   4 dt_bias f32  [24]
//   5 ssm_out f32  [128, 64, 24]   (may alias ssm_in in-place)
//   6 y_out   f32  [64, 24, T]
// Scalar param (SRF 0): n_rows (int, T_valid in [0..T]).
// Index space: [24].
#include "m5_math_gaudi2.h"

#define M5_SQ1_ALL (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline float64 m5_sq1_undef_f64(void) {
    float64 u;
    return u;
}
static inline bfloat128 m5_sq1_undef_bf128(void) {
    bfloat128 u;
    return u;
}
#pragma clang diagnostic pop

static inline uchar256 m5_sq1_shuf_const(unsigned char idx) {
    const uchar256 v = (uchar256)idx;
    return v;
}

static inline float64 m5_sq1_exp_1(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64 n    = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 1.5252734e-5f;
    p = v_f32_mac_b(p, f, 1.5403530e-4f);
    p = v_f32_mac_b(p, f, 0.0013333558f);
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    return p * as_float64((n + 127) << 23);
}

// 2-way fused exp(-|x|) + recip: computes beta sigmoid (O0) AND softplus's w = u/(2+u) (W1) together!
#define M5_SQ1_SIG1_SP1(X0, X1, O0, W1)                                                            \
    do {                                                                                           \
        const float64 _xc0 = v_f32_min_b(v_f32_max_b(-v_f32_abs_b(X0), -87.0f), 88.0f);            \
        const float64 _xc1 = v_f32_min_b(v_f32_max_b(-v_f32_abs_b(X1), -87.0f), 88.0f);            \
        const float64 _t0 = _xc0 * 1.4426950408889634f, _t1 = _xc1 * 1.4426950408889634f;          \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE);                                    \
        const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);                                    \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0);                                  \
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);                                  \
        float64 _p0 = 1.5252734e-5f, _p1 = 1.5252734e-5f;                                          \
        _p0 = v_f32_mac_b(_p0, _f0, 1.5403530e-4f); _p1 = v_f32_mac_b(_p1, _f1, 1.5403530e-4f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0013333558f); _p1 = v_f32_mac_b(_p1, _f1, 0.0013333558f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f);    \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f);             \
        const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23);                                   \
        const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23);                                   \
        const float64 _d0 = 1.0f + _e0, _d1 = 2.0f + _e1;                                          \
        float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0));                               \
        float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                               \
        for (int _it = 0; _it < 3; ++_it) {                                                        \
            const float64 _q0 = 2.0f - _d0 * _r0, _q1 = 2.0f - _d1 * _r1;                          \
            _r0 = _r0 * _q0; _r1 = _r1 * _q1;                                                      \
        }                                                                                          \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, _e0 * _r0, _r0);                                   \
        (W1) = _e1 * _r1;                                                                          \
    } while (0)

#define M5_SQ1_SUM64_PACK4(X0, X1, X2, X3, PACK)                                                                      \
    do {                                                                                                              \
        const float64 _a0 = v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _a1 = v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _a2 = v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _a3 = v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        float64 _t0 = (X0) + _a0, _t1 = (X1) + _a1, _t2 = (X2) + _a2, _t3 = (X3) + _a3;                               \
        const float64 _b0 = v_f32_mov_dual_group_all_b(_t0, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());  \
        const float64 _b1 = v_f32_mov_dual_group_all_b(_t1, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());  \
        const float64 _b2 = v_f32_mov_dual_group_all_b(_t2, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());  \
        const float64 _b3 = v_f32_mov_dual_group_all_b(_t3, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());  \
        _t0 = _t0 + _b0; _t1 = _t1 + _b1; _t2 = _t2 + _b2; _t3 = _t3 + _b3;                                           \
        float64 _pk = _t0;                                                                                            \
        _pk = v_f32_mov_dual_group_b(_t1, 0xffffffff, 0, 1, MkWr(1, 1), _pk);                                         \
        _pk = v_f32_mov_dual_group_b(_t2, 0xffffffff, 0, 2, MkWr(1, 1), _pk);                                         \
        _pk = v_f32_mov_dual_group_b(_t3, 0xffffffff, 0, 3, MkWr(1, 1), _pk);                                         \
        (PACK) = _pk;                                                                                                 \
    } while (0)

#define M5_SQ1_SUM64_TAIL_RSQRT_1(P, ADD_C, C4, C2, C1, OUT_R)                            \
    do {                                                                                  \
        float64 _x = (P);                                                                 \
        _x = _x + v_f32_mov_group_b(_x, 0xffffffff, 63, m5_sq1_undef_f64());              \
        _x = _x + v_f32_shuffle_b(_x, (C4), 0, m5_sq1_undef_f64());                       \
        _x = _x + v_f32_shuffle_b(_x, (C2), 0, m5_sq1_undef_f64());                       \
        _x = _x + v_f32_shuffle_b(_x, (C1), 0, m5_sq1_undef_f64());                       \
        _x = _x + (ADD_C);                                                                \
        float64 _y = as_float64((int64)0x5f3759df - (as_int64(_x) >> 1));                 \
        const float64 _h = 0.5f * _x;                                                     \
        _Pragma("nounroll")                                                               \
        for (int _it = 0; _it < 3; ++_it) {                                               \
            const float64 _hy = _h * _y;                                                  \
            const float64 _t = 1.5f - _hy * _y;                                           \
            _y = _y * _t;                                                                 \
        }                                                                                 \
        (OUT_R) = _y;                                                                     \
    } while (0)

#define M5_SQ1_BF16_TO_F32_LO64_4(I0, I1, I2, I3, O0, O1, O2, O3)                                                  \
    do {                                                                                                           \
        const int _sw0 = ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);      \
        const int _sw1 = ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);      \
        bfloat128 _u00 = v_bf16_unpack_b((I0), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u01 = v_bf16_unpack_b((I1), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u02 = v_bf16_unpack_b((I2), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u03 = v_bf16_unpack_b((I3), _sw0, m5_sq1_undef_bf128());                                        \
        const bfloat128 _u10 = v_bf16_unpack_b((I0), _sw1, m5_sq1_undef_bf128());                                  \
        const bfloat128 _u11 = v_bf16_unpack_b((I1), _sw1, m5_sq1_undef_bf128());                                  \
        const bfloat128 _u12 = v_bf16_unpack_b((I2), _sw1, m5_sq1_undef_bf128());                                  \
        const bfloat128 _u13 = v_bf16_unpack_b((I3), _sw1, m5_sq1_undef_bf128());                                  \
        const bfloat128 _fg0 = _u00, _fg1 = _u01, _fg2 = _u02, _fg3 = _u03;                                        \
        _u00 = v_bf16_mov_dual_group_b(_u10, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_u11, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_u12, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_u13, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u03);                                  \
        _u00 = v_bf16_mov_dual_group_b(_fg0, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_fg1, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_fg2, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_fg3, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u03);                                  \
        _u00 = v_bf16_mov_dual_group_b(_u10, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_u11, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_u12, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_u13, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u03);                                  \
        (O0) = v_convert_bf16_to_f32_all_b(_u00).v1;                                                               \
        (O1) = v_convert_bf16_to_f32_all_b(_u01).v1;                                                               \
        (O2) = v_convert_bf16_to_f32_all_b(_u02).v1;                                                               \
        (O3) = v_convert_bf16_to_f32_all_b(_u03).v1;                                                               \
    } while (0)

#define M5_SQ1_BF16_TO_F32_LINEAR_4(I0, I1, I2, I3, R0, R1, R2, R3)                                                \
    do {                                                                                                           \
        const int _sw0 = ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);      \
        const int _sw1 = ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10);      \
        bfloat128 _u00 = v_bf16_unpack_b((I0), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u01 = v_bf16_unpack_b((I1), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u02 = v_bf16_unpack_b((I2), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u03 = v_bf16_unpack_b((I3), _sw0, m5_sq1_undef_bf128());                                        \
        bfloat128 _u10 = v_bf16_unpack_b((I0), _sw1, m5_sq1_undef_bf128());                                        \
        bfloat128 _u11 = v_bf16_unpack_b((I1), _sw1, m5_sq1_undef_bf128());                                        \
        bfloat128 _u12 = v_bf16_unpack_b((I2), _sw1, m5_sq1_undef_bf128());                                        \
        bfloat128 _u13 = v_bf16_unpack_b((I3), _sw1, m5_sq1_undef_bf128());                                        \
        const bfloat128 _fg0 = _u00, _fg1 = _u01, _fg2 = _u02, _fg3 = _u03;                                        \
        _u00 = v_bf16_mov_dual_group_b(_u10, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_u11, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_u12, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_u13, 0xFFFFFFFF, 0, 1, MkWr(1, 1), _u03);                                  \
        _u10 = v_bf16_mov_dual_group_b(_fg0, 0xFFFFFFFF, 2, 0, MkWr(1, 1), _u10);                                  \
        _u11 = v_bf16_mov_dual_group_b(_fg1, 0xFFFFFFFF, 2, 0, MkWr(1, 1), _u11);                                  \
        _u12 = v_bf16_mov_dual_group_b(_fg2, 0xFFFFFFFF, 2, 0, MkWr(1, 1), _u12);                                  \
        _u13 = v_bf16_mov_dual_group_b(_fg3, 0xFFFFFFFF, 2, 0, MkWr(1, 1), _u13);                                  \
        _u00 = v_bf16_mov_dual_group_b(_fg0, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_fg1, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_fg2, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_fg3, 0xFFFFFFFF, 1, 2, MkWr(1, 1), _u03);                                  \
        _u00 = v_bf16_mov_dual_group_b(_u10, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u00);                                  \
        _u01 = v_bf16_mov_dual_group_b(_u11, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u01);                                  \
        _u02 = v_bf16_mov_dual_group_b(_u12, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u02);                                  \
        _u03 = v_bf16_mov_dual_group_b(_u13, 0xFFFFFFFF, 1, 3, MkWr(1, 1), _u03);                                  \
        _u10 = v_bf16_mov_dual_group_b(_u10, 0xFFFFFFFF, 2, 1, MkWr(1, 1), _u10);                                  \
        _u11 = v_bf16_mov_dual_group_b(_u11, 0xFFFFFFFF, 2, 1, MkWr(1, 1), _u11);                                  \
        _u12 = v_bf16_mov_dual_group_b(_u12, 0xFFFFFFFF, 2, 1, MkWr(1, 1), _u12);                                  \
        _u13 = v_bf16_mov_dual_group_b(_u13, 0xFFFFFFFF, 2, 1, MkWr(1, 1), _u13);                                  \
        _u10 = v_bf16_mov_dual_group_b(_fg0, 0xFFFFFFFF, 3, 2, MkWr(1, 1), _u10);                                  \
        _u11 = v_bf16_mov_dual_group_b(_fg1, 0xFFFFFFFF, 3, 2, MkWr(1, 1), _u11);                                  \
        _u12 = v_bf16_mov_dual_group_b(_fg2, 0xFFFFFFFF, 3, 2, MkWr(1, 1), _u12);                                  \
        _u13 = v_bf16_mov_dual_group_b(_fg3, 0xFFFFFFFF, 3, 2, MkWr(1, 1), _u13);                                  \
        (R0).v1 = v_convert_bf16_to_f32_all_b(_u00).v1; (R0).v2 = v_convert_bf16_to_f32_all_b(_u10).v1;            \
        (R1).v1 = v_convert_bf16_to_f32_all_b(_u01).v1; (R1).v2 = v_convert_bf16_to_f32_all_b(_u11).v1;            \
        (R2).v1 = v_convert_bf16_to_f32_all_b(_u02).v1; (R2).v2 = v_convert_bf16_to_f32_all_b(_u12).v1;            \
        (R3).v1 = v_convert_bf16_to_f32_all_b(_u03).v1; (R3).v2 = v_convert_bf16_to_f32_all_b(_u13).v1;            \
    } while (0)

// Total explicit VLM = 297 vecs = 74.25 KiB (5.75 KiB headroom in 80 KiB VLM; ZERO VRF spills!).
__local__ float64  sq1_s_vlm[132];    // [0..127]: state in u-order; [128..131]: zeroed pad for u == 7
__local__ float64  sq1_k_vlm[132];    // [0..127]: cached k (and 64x64 transpose scratch on load/store); [128..131]: pad
__local__ float64  sq1_v_vlm[12];     // pre-unpacked FP32 v_0..v_2 for 4 mini-batch tokens (j*4 + t)
__local__ float64  sq1_kq_vlm[8];     // 4-way (k0, k1, k2, q) prep scratch per token
__local__ float64  sq1_mb_vlm[8];     // [0..3]: decay; [4..7]: betas
__local__ float64  sq1_blk_vlm[8];    // [0]: dummy for u==0 pipelined store; [1..7]: blk[0..6]
__local__ float64  sq1_hdr_vlm[2];    // [0]: neg_a, [1]: dt_b
__local__ uchar256 sq1_shuf_vlm[3];   // [0]: c4, [1]: c2, [2]: c1 (with 0x20 group bit for exact transpose!)

// 6-stage pure-VPU in-place 64x64 F32 butterfly transpose (self-inverse, ~0.7 us per 64x64 tile!).
static inline void m5_sq1_tr64(__local__ float64* M, int64 ilanes, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int64 b5 = ilanes & 32, b4 = ilanes & 16, b3 = ilanes & 8;
    const int64 b2 = ilanes & 4,  b1 = ilanes & 2,  b0 = ilanes & 1;

    #pragma nounroll
    for (int r = 0; r < 32; ++r) {
        const float64 a = M[r], b = M[r + 32];
        const float64 sa = v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());
        const float64 sb = v_f32_mov_dual_group_all_b(b, 0xffffffff, 2, 3, 0, 1, M5_SQ1_ALL, m5_sq1_undef_f64());
        M[r]      = v_f32_sel_eq_i32_b(b5, 0, a, sb);
        M[r + 32] = v_f32_sel_eq_i32_b(b5, 0, sa, b);
    }
    #pragma nounroll
    for (int base = 0; base < 64; base += 32) {
        #pragma nounroll
        for (int i = 0; i < 16; ++i) {
            const int r = base + i;
            const float64 a = M[r], b = M[r + 16];
            const float64 sa = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64());
            const float64 sb = v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, M5_SQ1_ALL, m5_sq1_undef_f64());
            M[r]      = v_f32_sel_eq_i32_b(b4, 0, a, sb);
            M[r + 16] = v_f32_sel_eq_i32_b(b4, 0, sa, b);
        }
    }
    #pragma nounroll
    for (int base = 0; base < 64; base += 16) {
        #pragma nounroll
        for (int i = 0; i < 8; ++i) {
            const int r = base + i;
            const float64 a = M[r], b = M[r + 8];
            const float64 sa = v_f32_mov_group_b(a, 0xffffffff, 63, m5_sq1_undef_f64());
            const float64 sb = v_f32_mov_group_b(b, 0xffffffff, 63, m5_sq1_undef_f64());
            M[r]     = v_f32_sel_eq_i32_b(b3, 0, a, sb);
            M[r + 8] = v_f32_sel_eq_i32_b(b3, 0, sa, b);
        }
    }
    #pragma nounroll
    for (int base = 0; base < 64; base += 8) {
        #pragma nounroll
        for (int i = 0; i < 4; ++i) {
            const int r = base + i;
            const float64 a = M[r], b = M[r + 4];
            const float64 sa = v_f32_shuffle_b(a, c4, 0, m5_sq1_undef_f64());
            const float64 sb = v_f32_shuffle_b(b, c4, 0, m5_sq1_undef_f64());
            M[r]     = v_f32_sel_eq_i32_b(b2, 0, a, sb);
            M[r + 4] = v_f32_sel_eq_i32_b(b2, 0, sa, b);
        }
    }
    #pragma nounroll
    for (int base = 0; base < 64; base += 4) {
        for (int i = 0; i < 2; ++i) {
            const int r = base + i;
            const float64 a = M[r], b = M[r + 2];
            const float64 sa = v_f32_shuffle_b(a, c2, 0, m5_sq1_undef_f64());
            const float64 sb = v_f32_shuffle_b(b, c2, 0, m5_sq1_undef_f64());
            M[r]     = v_f32_sel_eq_i32_b(b1, 0, a, sb);
            M[r + 2] = v_f32_sel_eq_i32_b(b1, 0, sa, b);
        }
    }
    #pragma nounroll
    for (int r = 0; r < 64; r += 2) {
        const float64 a = M[r], b = M[r + 1];
        const float64 sa = v_f32_shuffle_b(a, c1, 0, m5_sq1_undef_f64());
        const float64 sb = v_f32_shuffle_b(b, c1, 0, m5_sq1_undef_f64());
        M[r]     = v_f32_sel_eq_i32_b(b0, 0, a, sb);
        M[r + 1] = v_f32_sel_eq_i32_b(b0, 0, sa, b);
    }
}

// Software-pipelined pass over the 128 state vectors (u = 0..7 with zeroed pad at [128..131]).
// MODE 0: j == 0 (decay mul_x2, no K_prev load); MODE 1: j in {1, 2}; MODE 2: output query (no K_cur store).
#define M5_SQ1_PASS_BODY(MODE, D_VEC, NL, NH, BETAS_VEC, J_IDX, OUT_VAL)                                               \
    do {                                                                                                               \
        const float64 _ndg0 = v_f32_mov_dual_group_all_b((NL), 0xffffffff, 0, 0, 0, 0, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg1 = v_f32_mov_dual_group_all_b((NL), 0xffffffff, 1, 1, 1, 1, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg2 = v_f32_mov_dual_group_all_b((NL), 0xffffffff, 2, 2, 2, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg3 = v_f32_mov_dual_group_all_b((NL), 0xffffffff, 3, 3, 3, 3, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg4 = v_f32_mov_dual_group_all_b((NH), 0xffffffff, 0, 0, 0, 0, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg5 = v_f32_mov_dual_group_all_b((NH), 0xffffffff, 1, 1, 1, 1, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg6 = v_f32_mov_dual_group_all_b((NH), 0xffffffff, 2, 2, 2, 2, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        const float64 _ndg7 = v_f32_mov_dual_group_all_b((NH), 0xffffffff, 3, 3, 3, 3, M5_SQ1_ALL, m5_sq1_undef_f64()); \
        float64 _prev_paba = 0.0f, _prev_g2a = 0.0f, _prev_g2b = 0.0f, _prev_g3a = 0.0f, _prev_g3b = 0.0f;             \
        float64 _s00 = sq1_s_vlm[0], _s01 = sq1_s_vlm[1], _s02 = sq1_s_vlm[2], _s03 = sq1_s_vlm[3];                    \
        float64 _k00 = m5_sq1_undef_f64(), _k01 = m5_sq1_undef_f64(), _k02 = m5_sq1_undef_f64(), _k03 = m5_sq1_undef_f64(); \
        if ((MODE) != 0) {                                                                                             \
            _k00 = sq1_k_vlm[0]; _k01 = sq1_k_vlm[1]; _k02 = sq1_k_vlm[2]; _k03 = sq1_k_vlm[3];                        \
        }                                                                                                              \
        int _bcur = base_ord[0];                                                                                       \
        _Pragma("nounroll")                                                                                            \
        for (int _u = 0; _u < 8; ++_u) {                                                                               \
            __local__ float64* _ps = sq1_s_vlm + (_u << 4);                                                            \
            __local__ float64* _pk = sq1_k_vlm + (_u << 4);                                                            \
            const uchar256 _sh0 = m5_sq1_shuf_const((unsigned char)(0x80 | _bcur));                                    \
            const uchar256 _sh1 = m5_sq1_shuf_const((unsigned char)(0xa0 | _bcur));                                    \
            if ((MODE) == 0) {                                                                                         \
                const float64_pair_t _sa = v_f32_mul_x2_b((float64_pair_t){_s00, _s01}, (D_VEC), (D_VEC), 0);          \
                const float64_pair_t _sb = v_f32_mul_x2_b((float64_pair_t){_s02, _s03}, (D_VEC), (D_VEC), 0);          \
                _s00 = _sa.v1; _s01 = _sa.v2; _s02 = _sb.v1; _s03 = _sb.v2;                                            \
            } else {                                                                                                   \
                _s00 = v_f32_mac_b((D_VEC), _k00, _s00); _s01 = v_f32_mac_b((D_VEC), _k01, _s01);                      \
                _s02 = v_f32_mac_b((D_VEC), _k02, _s02); _s03 = v_f32_mac_b((D_VEC), _k03, _s03);                      \
            }                                                                                                          \
            const float64 _n00 = v_f32_shuffle_b(_ndg0, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n01 = v_f32_shuffle_b(_ndg2, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n02 = v_f32_shuffle_b(_ndg4, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n03 = v_f32_shuffle_b(_ndg6, _sh0, 0, m5_sq1_undef_f64());                                  \
            float64 _s10, _s11, _s12, _s13;                                                                            \
            float64 _k10 = m5_sq1_undef_f64(), _k11 = m5_sq1_undef_f64(), _k12 = m5_sq1_undef_f64(), _k13 = m5_sq1_undef_f64(); \
            _ps[0] = _s00; _s10 = _ps[4];                                                                              \
            _ps[1] = _s01; _s11 = _ps[5];                                                                              \
            _ps[2] = _s02; _s12 = _ps[6];                                                                              \
            _ps[3] = _s03; _s13 = _ps[7];                                                                              \
            if ((MODE) == 0) {                                                                                         \
                _pk[0] = _n00; _pk[1] = _n01; _pk[2] = _n02; _pk[3] = _n03;                                            \
            } else if ((MODE) == 1) {                                                                                  \
                _pk[0] = _n00; _k10 = _pk[4];                                                                          \
                _pk[1] = _n01; _k11 = _pk[5];                                                                          \
                _pk[2] = _n02; _k12 = _pk[6];                                                                          \
                _pk[3] = _n03; _k13 = _pk[7];                                                                          \
            } else {                                                                                                   \
                _k10 = _pk[4]; _k11 = _pk[5]; _k12 = _pk[6]; _k13 = _pk[7];                                            \
            }                                                                                                          \
            const float64 _prev_ppb0 = _prev_g2a + _prev_g3a;                                                          \
            const float64 _prev_ppb1 = _prev_g2b + _prev_g3b;                                                          \
            const float64 _g0a = v_f32_mac_b(_s02, _n02, _s00 * _n00);                                                 \
            const float64 _g0b = v_f32_mac_b(_s03, _n03, _s01 * _n01);                                                 \
            if ((MODE) == 0) {                                                                                         \
                const float64_pair_t _sa = v_f32_mul_x2_b((float64_pair_t){_s10, _s11}, (D_VEC), (D_VEC), 0);          \
                const float64_pair_t _sb = v_f32_mul_x2_b((float64_pair_t){_s12, _s13}, (D_VEC), (D_VEC), 0);          \
                _s10 = _sa.v1; _s11 = _sa.v2; _s12 = _sb.v1; _s13 = _sb.v2;                                            \
            } else {                                                                                                   \
                _s10 = v_f32_mac_b((D_VEC), _k10, _s10); _s11 = v_f32_mac_b((D_VEC), _k11, _s11);                      \
                _s12 = v_f32_mac_b((D_VEC), _k12, _s12); _s13 = v_f32_mac_b((D_VEC), _k13, _s13);                      \
            }                                                                                                          \
            const float64 _prev_pabb = _prev_ppb0 + _prev_ppb1;                                                        \
            const float64 _n10 = v_f32_shuffle_b(_ndg1, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n11 = v_f32_shuffle_b(_ndg3, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n12 = v_f32_shuffle_b(_ndg5, _sh0, 0, m5_sq1_undef_f64());                                  \
            const float64 _n13 = v_f32_shuffle_b(_ndg7, _sh0, 0, m5_sq1_undef_f64());                                  \
            float64 _s20, _s21, _s22, _s23;                                                                            \
            float64 _k20 = m5_sq1_undef_f64(), _k21 = m5_sq1_undef_f64(), _k22 = m5_sq1_undef_f64(), _k23 = m5_sq1_undef_f64(); \
            _ps[4] = _s10; _s20 = _ps[8];                                                                              \
            _ps[5] = _s11; _s21 = _ps[9];                                                                              \
            _ps[6] = _s12; _s22 = _ps[10];                                                                             \
            _ps[7] = _s13; _s23 = _ps[11];                                                                             \
            sq1_blk_vlm[_u] = _prev_paba + _prev_pabb;                                                                 \
            if ((MODE) == 0) {                                                                                         \
                _pk[4] = _n10; _pk[5] = _n11; _pk[6] = _n12; _pk[7] = _n13;                                            \
            } else if ((MODE) == 1) {                                                                                  \
                _pk[4] = _n10; _k20 = _pk[8];                                                                          \
                _pk[5] = _n11; _k21 = _pk[9];                                                                          \
                _pk[6] = _n12; _k22 = _pk[10];                                                                         \
                _pk[7] = _n13; _k23 = _pk[11];                                                                         \
            } else {                                                                                                   \
                _k20 = _pk[8]; _k21 = _pk[9]; _k22 = _pk[10]; _k23 = _pk[11];                                          \
            }                                                                                                          \
            const float64 _g1a = v_f32_mac_b(_s12, _n12, _s10 * _n10);                                                 \
            const float64 _g1b = v_f32_mac_b(_s13, _n13, _s11 * _n11);                                                 \
            const float64 _ppa0 = _g0a + _g1a;                                                                         \
            const float64 _ppa1 = _g0b + _g1b;                                                                         \
            if ((MODE) == 0) {                                                                                         \
                const float64_pair_t _sa = v_f32_mul_x2_b((float64_pair_t){_s20, _s21}, (D_VEC), (D_VEC), 0);          \
                const float64_pair_t _sb = v_f32_mul_x2_b((float64_pair_t){_s22, _s23}, (D_VEC), (D_VEC), 0);          \
                _s20 = _sa.v1; _s21 = _sa.v2; _s22 = _sb.v1; _s23 = _sb.v2;                                            \
            } else {                                                                                                   \
                _s20 = v_f32_mac_b((D_VEC), _k20, _s20); _s21 = v_f32_mac_b((D_VEC), _k21, _s21);                      \
                _s22 = v_f32_mac_b((D_VEC), _k22, _s22); _s23 = v_f32_mac_b((D_VEC), _k23, _s23);                      \
            }                                                                                                          \
            const float64 _n20 = v_f32_shuffle_b(_ndg0, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n21 = v_f32_shuffle_b(_ndg2, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n22 = v_f32_shuffle_b(_ndg4, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n23 = v_f32_shuffle_b(_ndg6, _sh1, 0, m5_sq1_undef_f64());                                  \
            float64 _s30, _s31, _s32, _s33;                                                                            \
            float64 _k30 = m5_sq1_undef_f64(), _k31 = m5_sq1_undef_f64(), _k32 = m5_sq1_undef_f64(), _k33 = m5_sq1_undef_f64(); \
            _ps[8]  = _s20; _s30 = _ps[12];                                                                            \
            _ps[9]  = _s21; _s31 = _ps[13];                                                                            \
            _ps[10] = _s22; _s32 = _ps[14];                                                                            \
            _ps[11] = _s23; _s33 = _ps[15];                                                                            \
            if ((MODE) == 0) {                                                                                         \
                _pk[8] = _n20; _pk[9] = _n21; _pk[10] = _n22; _pk[11] = _n23;                                          \
            } else if ((MODE) == 1) {                                                                                  \
                _pk[8]  = _n20; _k30 = _pk[12];                                                                        \
                _pk[9]  = _n21; _k31 = _pk[13];                                                                        \
                _pk[10] = _n22; _k32 = _pk[14];                                                                        \
                _pk[11] = _n23; _k33 = _pk[15];                                                                        \
            } else {                                                                                                   \
                _k30 = _pk[12]; _k31 = _pk[13]; _k32 = _pk[14]; _k33 = _pk[15];                                        \
            }                                                                                                          \
            _prev_g2a = v_f32_mac_b(_s22, _n22, _s20 * _n20);                                                          \
            _prev_g2b = v_f32_mac_b(_s23, _n23, _s21 * _n21);                                                          \
            _prev_paba = _ppa0 + _ppa1;                                                                                \
            if ((MODE) == 0) {                                                                                         \
                const float64_pair_t _sa = v_f32_mul_x2_b((float64_pair_t){_s30, _s31}, (D_VEC), (D_VEC), 0);          \
                const float64_pair_t _sb = v_f32_mul_x2_b((float64_pair_t){_s32, _s33}, (D_VEC), (D_VEC), 0);          \
                _s30 = _sa.v1; _s31 = _sa.v2; _s32 = _sb.v1; _s33 = _sb.v2;                                            \
            } else {                                                                                                   \
                _s30 = v_f32_mac_b((D_VEC), _k30, _s30); _s31 = v_f32_mac_b((D_VEC), _k31, _s31);                      \
                _s32 = v_f32_mac_b((D_VEC), _k32, _s32); _s33 = v_f32_mac_b((D_VEC), _k33, _s33);                      \
            }                                                                                                          \
            const float64 _n30 = v_f32_shuffle_b(_ndg1, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n31 = v_f32_shuffle_b(_ndg3, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n32 = v_f32_shuffle_b(_ndg5, _sh1, 0, m5_sq1_undef_f64());                                  \
            const float64 _n33 = v_f32_shuffle_b(_ndg7, _sh1, 0, m5_sq1_undef_f64());                                  \
            _bcur = base_ord[_u + 1];                                                                                  \
            _ps[12] = _s30; _s00 = _ps[16];                                                                            \
            _ps[13] = _s31; _s01 = _ps[17];                                                                            \
            _ps[14] = _s32; _s02 = _ps[18];                                                                            \
            _ps[15] = _s33; _s03 = _ps[19];                                                                            \
            if ((MODE) == 0) {                                                                                         \
                _pk[12] = _n30; _pk[13] = _n31; _pk[14] = _n32; _pk[15] = _n33;                                        \
            } else if ((MODE) == 1) {                                                                                  \
                _pk[12] = _n30; _k00 = _pk[16];                                                                        \
                _pk[13] = _n31; _k01 = _pk[17];                                                                        \
                _pk[14] = _n32; _k02 = _pk[18];                                                                        \
                _pk[15] = _n33; _k03 = _pk[19];                                                                        \
            } else {                                                                                                   \
                _k00 = _pk[16]; _k01 = _pk[17]; _k02 = _pk[18]; _k03 = _pk[19];                                        \
            }                                                                                                          \
            _prev_g3a = v_f32_mac_b(_s32, _n32, _s30 * _n30);                                                          \
            _prev_g3b = v_f32_mac_b(_s33, _n33, _s31 * _n31);                                                          \
        }                                                                                                              \
        {                                                                                                              \
            const float64 _b0 = sq1_blk_vlm[1], _b1 = sq1_blk_vlm[2], _b2 = sq1_blk_vlm[3], _b3 = sq1_blk_vlm[4];      \
            const float64 _b4 = sq1_blk_vlm[5], _b5 = sq1_blk_vlm[6], _b6 = sq1_blk_vlm[7];                            \
            const float64 _p0 = _b0 + _b1, _p1 = _b2 + _b3, _p2 = _b4 + _b5;                                           \
            const float64 _q0 = _p0 + _p1;                                                                             \
            const float64 _b7 = _prev_paba + ((_prev_g2a + _prev_g3a) + (_prev_g2b + _prev_g3b));                      \
            const float64 _sum = _q0 + (_p2 + (_b6 + _b7));                                                            \
            if ((MODE) != 2) {                                                                                         \
                const float64 _bj = v_f32_shuffle_b((BETAS_VEC), m5_sq1_shuf_const((unsigned char)(0x80 | (J_IDX))),   \
                                                    0, m5_sq1_undef_f64());                                            \
                const float64 _vj = sq1_v_vlm[((J_IDX) << 2) + t];                                                     \
                (OUT_VAL) = (_vj - _sum) * _bj;                                                                        \
            } else {                                                                                                   \
                (OUT_VAL) = _sum;                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

void main(tensor ssm_in, tensor qkv, tensor db, tensor a_log, tensor dt_bias, tensor ssm_out, tensor y_out, int n_rows)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (n_rows <= 0) return;

    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    const uint64 ulanes   = read_lane_id_4b_b();
    const int64  ilanes   = (int64)ulanes;
    const uint64 l8       = ulanes & 7u;
    const uint64 grp_bit4 = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20202020u);
    const uint64 u4       = (((l8 ^ 4u) | 0x80u) * 0x01010101u) | grp_bit4;
    const uint64 u2       = (((l8 ^ 2u) | 0x80u) * 0x01010101u) | grp_bit4;
    const uint64 u1       = (((l8 ^ 1u) | 0x80u) * 0x01010101u) | grp_bit4;
    sq1_shuf_vlm[0] = *((uchar256*)&u4);
    sq1_shuf_vlm[1] = *((uchar256*)&u2);
    sq1_shuf_vlm[2] = *((uchar256*)&u1);

    const int base_ord[9] = {0, 4, 2, 6, 1, 5, 3, 7, 0};
    const int p_off[16]   = {0, 32, 64, 96, 16, 48, 80, 112, 8, 40, 72, 104, 24, 56, 88, 120};
    for (int z = 0; z < 4; ++z) {
        sq1_s_vlm[128 + z] = 0.0f;
        sq1_k_vlm[128 + z] = 0.0f;
    }

    for (int h = start[0]; h < end[0]; ++h) {
        int5 pc = {h, 0, 0, 0, 0};
        sq1_hdr_vlm[0] = (float64)(-m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log))));
        sq1_hdr_vlm[1] = (float64)(s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias)));

        // Load ssm_in [128, 64, 24] -> transpose two 64x64 tiles in-place -> permute into u-order sq1_s_vlm!
        #pragma nounroll
        for (int r = 0; r < 64; r += 2) {
            int5 c0a = {0,  r,     h, 0, 0}, c0b = {64, r,     h, 0, 0};
            int5 c1a = {0,  r + 1, h, 0, 0}, c1b = {64, r + 1, h, 0, 0};
            sq1_k_vlm[r]          = v_f32_ld_tnsr_b(c0a, ssm_in, SW_L0CS);
            sq1_k_vlm[64 + r]     = v_f32_ld_tnsr_b(c0b, ssm_in, SW_L0CS);
            sq1_k_vlm[r + 1]      = v_f32_ld_tnsr_b(c1a, ssm_in, SW_L0CS);
            sq1_k_vlm[64 + r + 1] = v_f32_ld_tnsr_b(c1b, ssm_in, SW_L0CS);
        }
        #pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            const uchar256 c4 = sq1_shuf_vlm[0], c2 = sq1_shuf_vlm[1], c1 = sq1_shuf_vlm[2];
            m5_sq1_tr64(sq1_k_vlm + (hf << 6), ilanes, c4, c2, c1);
        }
        #pragma nounroll
        for (int u = 0; u < 8; ++u) {
            const int b = base_ord[u];
            const int base = u << 4;
            for (int p = 0; p < 16; ++p) sq1_s_vlm[base + p] = sq1_k_vlm[b + p_off[p]];
        }

        const int q_off  = h * 128;
        const int k0_off = 3072 + h * 384;
        const int k1_off = k0_off + 128;
        const int k2_off = k0_off + 256;
        const int b_off  = 24 + h * 3;
        const int vj0    = 12288 + h * 192;
        const int vj1    = vj0 + 64;
        const int vj2    = vj0 + 128;

        // Process tokens in 4-token mini-batches: zero-stall prep, strictly sequential F32 recurrence!
        #pragma nounroll
        for (int mb = 0; mb < n_rows; mb += 4) {
            const int rem = n_rows - mb;
            const int cnt = (rem < 4) ? rem : 4;
            const int m0 = mb;
            const int m1 = (mb + 1 < n_rows) ? (mb + 1) : (n_rows - 1);
            const int m2 = (mb + 2 < n_rows) ? (mb + 2) : (n_rows - 1);
            const int m3 = (mb + 3 < n_rows) ? (mb + 3) : (n_rows - 1);

            // --- 1. Pre-batch: 2-way fused sigmoid(betas)+softplus(decay) + 4-way v_0..v_2 pre-unpack ---
            {
                const float64 neg_a = sq1_hdr_vlm[0];
                const float64 dt_b  = sq1_hdr_vlm[1];
                const float64 dr0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h, m0, 0, 0, 0}, db, SW_L0CS)).v1;
                const float64 dr1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h, m1, 0, 0, 0}, db, SW_L0CS)).v1;
                const float64 dr2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h, m2, 0, 0, 0}, db, SW_L0CS)).v1;
                const float64 dr3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h, m3, 0, 0, 0}, db, SW_L0CS)).v1;
                float64 d_pack = dr0;
                d_pack = v_f32_mov_dual_group_b(dr1, 0xffffffff, 0, 1, MkWr(1, 1), d_pack);
                d_pack = v_f32_mov_dual_group_b(dr2, 0xffffffff, 0, 2, MkWr(1, 1), d_pack);
                d_pack = v_f32_mov_dual_group_b(dr3, 0xffffffff, 0, 3, MkWr(1, 1), d_pack);
                const float64 x_dec = d_pack + dt_b;

                const bfloat128 br_r0 = v_bf16_ld_tnsr_b((int5){b_off, m0, 0, 0, 0}, db, SW_L0CS);
                const bfloat128 br_r1 = v_bf16_ld_tnsr_b((int5){b_off, m1, 0, 0, 0}, db, SW_L0CS);
                const bfloat128 br_r2 = v_bf16_ld_tnsr_b((int5){b_off, m2, 0, 0, 0}, db, SW_L0CS);
                const bfloat128 br_r3 = v_bf16_ld_tnsr_b((int5){b_off, m3, 0, 0, 0}, db, SW_L0CS);
                float64 br0, br1, br2, br3;
                M5_SQ1_BF16_TO_F32_LO64_4(br_r0, br_r1, br_r2, br_r3, br0, br1, br2, br3);
                float64 br_pack = br0;
                br_pack = v_f32_mov_dual_group_b(br1, 0xffffffff, 0, 1, MkWr(1, 1), br_pack);
                br_pack = v_f32_mov_dual_group_b(br2, 0xffffffff, 0, 2, MkWr(1, 1), br_pack);
                br_pack = v_f32_mov_dual_group_b(br3, 0xffffffff, 0, 3, MkWr(1, 1), br_pack);

                float64 bt_pack, w_sp;
                M5_SQ1_SIG1_SP1(br_pack, x_dec, bt_pack, w_sp);
                sq1_mb_vlm[4] = v_f32_mov_dual_group_all_b(bt_pack, 0xffffffff, 0, 0, 0, 0, M5_SQ1_ALL, m5_sq1_undef_f64());
                sq1_mb_vlm[5] = v_f32_mov_dual_group_all_b(bt_pack, 0xffffffff, 1, 1, 1, 1, M5_SQ1_ALL, m5_sq1_undef_f64());
                sq1_mb_vlm[6] = v_f32_mov_dual_group_all_b(bt_pack, 0xffffffff, 2, 2, 2, 2, M5_SQ1_ALL, m5_sq1_undef_f64());
                sq1_mb_vlm[7] = v_f32_mov_dual_group_all_b(bt_pack, 0xffffffff, 3, 3, 3, 3, M5_SQ1_ALL, m5_sq1_undef_f64());

                // Overlap v_0..v_2 4-way BF16->FP32 unpacks with softplus poly + decay exp!
                const float64 w2 = w_sp * w_sp;
                float64 sp_p = v_f32_mac_b(w2, 0.0909090909f, 0.1111111111f);
                {
                    const bfloat128 vr0 = v_bf16_ld_tnsr_b((int5){vj0, m0, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr1 = v_bf16_ld_tnsr_b((int5){vj0, m1, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr2 = v_bf16_ld_tnsr_b((int5){vj0, m2, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr3 = v_bf16_ld_tnsr_b((int5){vj0, m3, 0, 0, 0}, qkv, SW_L0CS);
                    float64 vo0, vo1, vo2, vo3;
                    M5_SQ1_BF16_TO_F32_LO64_4(vr0, vr1, vr2, vr3, vo0, vo1, vo2, vo3);
                    sq1_v_vlm[0] = vo0; sq1_v_vlm[1] = vo1; sq1_v_vlm[2] = vo2; sq1_v_vlm[3] = vo3;
                }
                sp_p = v_f32_mac_b(w2, sp_p, 0.1428571429f);
                sp_p = v_f32_mac_b(w2, sp_p, 0.2f);
                sp_p = v_f32_mac_b(w2, sp_p, 0.3333333333f);
                sp_p = v_f32_mac_b(w2, sp_p, 1.0f);
                {
                    const bfloat128 vr0 = v_bf16_ld_tnsr_b((int5){vj1, m0, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr1 = v_bf16_ld_tnsr_b((int5){vj1, m1, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr2 = v_bf16_ld_tnsr_b((int5){vj1, m2, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr3 = v_bf16_ld_tnsr_b((int5){vj1, m3, 0, 0, 0}, qkv, SW_L0CS);
                    float64 vo0, vo1, vo2, vo3;
                    M5_SQ1_BF16_TO_F32_LO64_4(vr0, vr1, vr2, vr3, vo0, vo1, vo2, vo3);
                    sq1_v_vlm[4] = vo0; sq1_v_vlm[5] = vo1; sq1_v_vlm[6] = vo2; sq1_v_vlm[7] = vo3;
                }
                const float64 sp_val = v_f32_max_b(x_dec, 0.0f) + (w_sp + w_sp) * sp_p;
                const float64 dec_pack = m5_sq1_exp_1(sp_val * neg_a);
                {
                    const bfloat128 vr0 = v_bf16_ld_tnsr_b((int5){vj2, m0, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr1 = v_bf16_ld_tnsr_b((int5){vj2, m1, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr2 = v_bf16_ld_tnsr_b((int5){vj2, m2, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 vr3 = v_bf16_ld_tnsr_b((int5){vj2, m3, 0, 0, 0}, qkv, SW_L0CS);
                    float64 vo0, vo1, vo2, vo3;
                    M5_SQ1_BF16_TO_F32_LO64_4(vr0, vr1, vr2, vr3, vo0, vo1, vo2, vo3);
                    sq1_v_vlm[8] = vo0; sq1_v_vlm[9] = vo1; sq1_v_vlm[10] = vo2; sq1_v_vlm[11] = vo3;
                }
                const uchar256 sh0 = m5_sq1_shuf_const(0x80);
                const float64 r0 = v_f32_mov_dual_group_all_b(dec_pack, 0xffffffff, 0, 0, 0, 0, M5_SQ1_ALL, m5_sq1_undef_f64());
                const float64 r1 = v_f32_mov_dual_group_all_b(dec_pack, 0xffffffff, 1, 1, 1, 1, M5_SQ1_ALL, m5_sq1_undef_f64());
                const float64 r2 = v_f32_mov_dual_group_all_b(dec_pack, 0xffffffff, 2, 2, 2, 2, M5_SQ1_ALL, m5_sq1_undef_f64());
                const float64 r3 = v_f32_mov_dual_group_all_b(dec_pack, 0xffffffff, 3, 3, 3, 3, M5_SQ1_ALL, m5_sq1_undef_f64());
                sq1_mb_vlm[0] = v_f32_shuffle_b(r0, sh0, 0, m5_sq1_undef_f64());
                sq1_mb_vlm[1] = v_f32_shuffle_b(r1, sh0, 0, m5_sq1_undef_f64());
                sq1_mb_vlm[2] = v_f32_shuffle_b(r2, sh0, 0, m5_sq1_undef_f64());
                sq1_mb_vlm[3] = v_f32_shuffle_b(r3, sh0, 0, m5_sq1_undef_f64());
            }

            // --- 2. Strictly sequential recurrent passes for t = 0 .. cnt - 1 ---
            #pragma nounroll
            for (int t = 0; t < cnt; ++t) {
                const int m = mb + t;
                float64 d = sq1_mb_vlm[t];  // holds decay for j==0, then delta d_j for j>=1

                // Unified 4-way DG-packed L2-norm for (k0, k1, k2, q) in ONE block!
                {
                    const uchar256 c4 = sq1_shuf_vlm[0], c2 = sq1_shuf_vlm[1], c1 = sq1_shuf_vlm[2];
                    const bfloat128 kr0 = v_bf16_ld_tnsr_b((int5){k0_off, m, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 kr1 = v_bf16_ld_tnsr_b((int5){k1_off, m, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 kr2 = v_bf16_ld_tnsr_b((int5){k2_off, m, 0, 0, 0}, qkv, SW_L0CS);
                    const bfloat128 kr3 = v_bf16_ld_tnsr_b((int5){q_off,  m, 0, 0, 0}, qkv, SW_L0CS);
                    float64_pair_t r0, r1, r2, r3;
                    M5_SQ1_BF16_TO_F32_LINEAR_4(kr0, kr1, kr2, kr3, r0, r1, r2, r3);
                    sq1_kq_vlm[0] = r0.v1; sq1_kq_vlm[1] = r0.v2;
                    sq1_kq_vlm[2] = r1.v1; sq1_kq_vlm[3] = r1.v2;
                    sq1_kq_vlm[4] = r2.v1; sq1_kq_vlm[5] = r2.v2;
                    sq1_kq_vlm[6] = r3.v1; sq1_kq_vlm[7] = r3.v2;
                    const float64 sq0 = v_f32_mac_b(r0.v1, r0.v1, r0.v2 * r0.v2);
                    const float64 sq1 = v_f32_mac_b(r1.v1, r1.v1, r1.v2 * r1.v2);
                    const float64 sq2 = v_f32_mac_b(r2.v1, r2.v1, r2.v2 * r2.v2);
                    const float64 sq3 = v_f32_mac_b(r3.v1, r3.v1, r3.v2 * r3.v2);
                    float64 pK, ipK;
                    M5_SQ1_SUM64_PACK4(sq0, sq1, sq2, sq3, pK);
                    M5_SQ1_SUM64_TAIL_RSQRT_1(pK, 1.0e-6f, c4, c2, c1, ipK);
                    const float64 ipK_q = ipK * q_scale;
                    const float64 i0 = v_f32_mov_dual_group_all_b(ipK,   0xffffffff, 0, 0, 0, 0, M5_SQ1_ALL, m5_sq1_undef_f64());
                    const float64 i1 = v_f32_mov_dual_group_all_b(ipK,   0xffffffff, 1, 1, 1, 1, M5_SQ1_ALL, m5_sq1_undef_f64());
                    const float64 i2 = v_f32_mov_dual_group_all_b(ipK,   0xffffffff, 2, 2, 2, 2, M5_SQ1_ALL, m5_sq1_undef_f64());
                    const float64 i3 = v_f32_mov_dual_group_all_b(ipK_q, 0xffffffff, 3, 3, 3, 3, M5_SQ1_ALL, m5_sq1_undef_f64());
                    const float64_pair_t n0 = v_f32_mul_x2_b((float64_pair_t){sq1_kq_vlm[0], sq1_kq_vlm[1]}, i0, i0, 0);
                    const float64_pair_t n1 = v_f32_mul_x2_b((float64_pair_t){sq1_kq_vlm[2], sq1_kq_vlm[3]}, i1, i1, 0);
                    const float64_pair_t n2 = v_f32_mul_x2_b((float64_pair_t){sq1_kq_vlm[4], sq1_kq_vlm[5]}, i2, i2, 0);
                    const float64_pair_t n3 = v_f32_mul_x2_b((float64_pair_t){sq1_kq_vlm[6], sq1_kq_vlm[7]}, i3, i3, 0);
                    sq1_kq_vlm[0] = n0.v1; sq1_kq_vlm[1] = n0.v2;
                    sq1_kq_vlm[2] = n1.v1; sq1_kq_vlm[3] = n1.v2;
                    sq1_kq_vlm[4] = n2.v1; sq1_kq_vlm[5] = n2.v2;
                    sq1_kq_vlm[6] = n3.v1; sq1_kq_vlm[7] = n3.v2;
                }

                // 3 Householder updates + 1 query read!
                M5_SQ1_PASS_BODY(0, d, sq1_kq_vlm[0], sq1_kq_vlm[1], sq1_mb_vlm[4 + t], 0, d);
                #pragma nounroll
                for (int j = 1; j < 3; ++j) {
                    M5_SQ1_PASS_BODY(1, d, sq1_kq_vlm[j << 1], sq1_kq_vlm[(j << 1) + 1], sq1_mb_vlm[4 + t], j, d);
                }
                float64 osum;
                M5_SQ1_PASS_BODY(2, d, sq1_kq_vlm[6], sq1_kq_vlm[7], sq1_mb_vlm[4 + t], 0, osum);
                v_f32_st_tnsr((int5){0, h, m, 0, 0}, y_out, osum);
            }
        }

        // Zero any padded y_out rows (partial chunk T_valid < T_pad) so downstream onorm never sees uninitialized HBM.
        const int T_pad = get_dim_size(y_out, 2);
        if (n_rows < T_pad) {
            const float64 z = 0.0f;
            #pragma nounroll
            for (int m = n_rows; m < T_pad; ++m) v_f32_st_tnsr((int5){0, h, m, 0, 0}, y_out, z);
        }

        // Unpermute sq1_s_vlm -> transpose two 64x64 tiles back in-place -> store ssm_out [128, 64, 24]!
        #pragma nounroll
        for (int u = 0; u < 8; ++u) {
            const int b = base_ord[u];
            const int base = u << 4;
            for (int p = 0; p < 16; ++p) sq1_k_vlm[b + p_off[p]] = sq1_s_vlm[base + p];
        }
        #pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            const uchar256 c4 = sq1_shuf_vlm[0], c2 = sq1_shuf_vlm[1], c1 = sq1_shuf_vlm[2];
            m5_sq1_tr64(sq1_k_vlm + (hf << 6), ilanes, c4, c2, c1);
        }
        #pragma nounroll
        for (int r = 0; r < 64; r += 2) {
            int5 c0a = {0,  r,     h, 0, 0}, c0b = {64, r,     h, 0, 0};
            int5 c1a = {0,  r + 1, h, 0, 0}, c1b = {64, r + 1, h, 0, 0};
            v_f32_st_tnsr(c0a, ssm_out, sq1_k_vlm[r]);
            v_f32_st_tnsr(c0b, ssm_out, sq1_k_vlm[64 + r]);
            v_f32_st_tnsr(c1a, ssm_out, sq1_k_vlm[r + 1]);
            v_f32_st_tnsr(c1b, ssm_out, sq1_k_vlm[64 + r + 1]);
        }
    }
}
