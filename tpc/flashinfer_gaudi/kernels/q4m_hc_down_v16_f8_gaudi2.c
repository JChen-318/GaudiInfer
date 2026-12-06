// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Batched (T=1..16) Pure-FP8 Fused HC Down [256, 8192] + silu(0.25*x) -> BF16 hc_d1 [256, T]!
// Reuses the exact same FP8 w_down [8192, 256] weight tensor (2.0 MiB read ONCE across up to 8 tokens) with 4-deep
// HBM weight prefetch, ZERO VRF spills, eliminating ALL 81 q4e_hc_silu_qtr_f8s_q8 launches + 81 SOB handoffs!
// Tensors (dim 0 fastest):
//   hn_f8     f8   [8192, T]
//   hn_sc     f32  [64, T]
//   w_down_f8 f8   [8192, 256]
//   w_down_s  f32  [256]        (natural per-output-row FP8 weight scale)
//   hc_d1     bf16 [256, T]
// Index space: [64] (64 x 4 = 256 output rows across 24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4HCDV_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define Q4HCDV_SUM64_4(X0, X1, X2, X3) do {                                                         \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, Q4HCDV_ALL_DG, (X0));          \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, Q4HCDV_ALL_DG, (X1));          \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, Q4HCDV_ALL_DG, (X2));          \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, Q4HCDV_ALL_DG, (X3));          \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, Q4HCDV_ALL_DG, (X0));          \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, Q4HCDV_ALL_DG, (X1));          \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, Q4HCDV_ALL_DG, (X2));          \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, Q4HCDV_ALL_DG, (X3));          \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, 63, (X0));                                          \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, 63, (X1));                                          \
    (X2) += v_f32_mov_group_b((X2), 0xffffffff, 63, (X2));                                          \
    (X3) += v_f32_mov_group_b((X3), 0xffffffff, 63, (X3));                                          \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c4, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c2, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));         \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));         \
    (X2) += v_f32_shuffle_b((X2), c1, 0, (X2)); (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));         \
} while (0)

#define Q4HCDV_SILU_QTR_STORE(P1, P2, R0, TOK) do {                                                 \
    float64_pair_t _p = {(P1), (P2)};                                                               \
    const float64_pair_t _bf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p));        \
    const float64 _q1 = _bf.v1 * 0.25f, _q2 = _bf.v2 * 0.25f;                                       \
    const float64 _c1 = v_f32_max_b(-v_f32_abs_b(_q1), -87.0f);                                     \
    const float64 _c2 = v_f32_max_b(-v_f32_abs_b(_q2), -87.0f);                                     \
    const float64 _t1 = _c1 * 1.4426950408889634f, _t2 = _c2 * 1.4426950408889634f;                 \
    const int64   _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);                                       \
    const int64   _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE);                                       \
    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);                                       \
    const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0);                                       \
    float64 _g1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f);                                   \
    float64 _g2 = v_f32_mac_b(0.0013333558f, _f2, 0.0096181291f);                                   \
    _g1 = v_f32_mac_b(_g1, _f1, 0.0555041087f); _g2 = v_f32_mac_b(_g2, _f2, 0.0555041087f);         \
    _g1 = v_f32_mac_b(_g1, _f1, 0.2402265070f); _g2 = v_f32_mac_b(_g2, _f2, 0.2402265070f);         \
    _g1 = v_f32_mac_b(_g1, _f1, 0.6931471806f); _g2 = v_f32_mac_b(_g2, _f2, 0.6931471806f);         \
    _g1 = v_f32_mac_b(_g1, _f1, 1.0f);          _g2 = v_f32_mac_b(_g2, _f2, 1.0f);                  \
    const float64 _e1 = _g1 * as_float64((_n1 + 127) << 23);                                        \
    const float64 _e2 = _g2 * as_float64((_n2 + 127) << 23);                                        \
    const float64 _d1 = 1.0f + _e1, _d2 = 1.0f + _e2;                                               \
    float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                                    \
    float64 _r2 = as_float64((int64)0x7ef311c3 - as_int64(_d2));                                    \
    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);                                 \
    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);                                 \
    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);                                 \
    _p.v1 = _q1 * v_f32_sel_less_f32_b(_q1, 0.0f, _e1 * _r1, _r1);                                  \
    _p.v2 = _q2 * v_f32_sel_less_f32_b(_q2, 0.0f, _e2 * _r2, _r2);                                  \
    int5 _oc = {(R0), (TOK), 0, 0, 0};                                                              \
    v_bf16_st_tnsr_partial(_oc, hc_d1, v_convert_f32_to_bf16_all_b(_p), 3, 0);                      \
} while (0)

__local__ float   q4hcdv_hsc[16];
__local__ float64 q4hcdv_p1[8];
__local__ float64 q4hcdv_p2[8];

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s, tensor hc_d1)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(hn_f8, 0);  // 8192
    const int T      = get_dim_size(hn_f8, 1);  // 4, 6, 8, 16

    const uint64 lanes  = read_lane_id_4b_b();
    const uint64 l8     = lanes & 7u;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4   = *((uchar256*)&c4u);
    const uchar256 c2   = *((uchar256*)&c2u);
    const uchar256 c1   = *((uchar256*)&c1u);
    const int64 ilanes  = (int64)lanes;

    for (int t = 0; t < T; ++t) {
        int5 scc = {0, t, 0, 0, 0};
        q4hcdv_hsc[t] = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc));
    }

    if (T == 4) {
        // Fast T=4 specialization: 2 rows x 4 tokens = 8 float256 accumulators (32 VRF, 0 spills, 4-deep HBM prefetch!)
        const float hsc0 = q4hcdv_hsc[0], hsc1 = q4hcdv_hsc[1], hsc2 = q4hcdv_hsc[2], hsc3 = q4hcdv_hsc[3];
        #pragma loop_unroll(1)
        for (int q = start[0]; q < end[0]; ++q) {
            const int r0 = q << 2;
            float64 p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
            float64 p2_0 = 0.0f, p2_1 = 0.0f, p2_2 = 0.0f, p2_3 = 0.0f;
            #pragma loop_unroll(1)
            for (int pair = 0; pair < 2; ++pair) {
                const int ra = r0 + (pair << 1);
                const int rb = ra + 1;
                int5 wa0 = {0,   ra, 0, 0, 0}, wb0 = {0,   rb, 0, 0, 0};
                int5 wa1 = {256, ra, 0, 0, 0}, wb1 = {256, rb, 0, 0, 0};
                minifloat256 w0a = v_f8_ld_tnsr_b(wa0, w_down_f8, SW_L0CS);
                minifloat256 w0b = v_f8_ld_tnsr_b(wb0, w_down_f8, SW_L0CS);
                minifloat256 w1a = v_f8_ld_tnsr_b(wa1, w_down_f8, SW_L0CS);
                minifloat256 w1b = v_f8_ld_tnsr_b(wb1, w_down_f8, SW_L0CS);
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int k = 0; k < K - 512; k += 512) {
                    int5 x0 = {k, 0, 0, 0, 0}, x1 = {k, 1, 0, 0, 0}, x2 = {k, 2, 0, 0, 0}, x3 = {k, 3, 0, 0, 0};
                    minifloat256 xv0 = v_f8_ld_tnsr_b(x0, hn_f8);
                    minifloat256 xv1 = v_f8_ld_tnsr_b(x1, hn_f8);
                    minifloat256 xv2 = v_f8_ld_tnsr_b(x2, hn_f8);
                    minifloat256 xv3 = v_f8_ld_tnsr_b(x3, hn_f8);
                    wa0[0] = k + 512; wb0[0] = k + 512;
                    a0 = v_f8_mac_acc32_b(xv0, w0a, a0, 0); b0 = v_f8_mac_acc32_b(xv0, w0b, b0, 0);
                    a1 = v_f8_mac_acc32_b(xv1, w0a, a1, 0); b1 = v_f8_mac_acc32_b(xv1, w0b, b1, 0);
                    a2 = v_f8_mac_acc32_b(xv2, w0a, a2, 0); b2 = v_f8_mac_acc32_b(xv2, w0b, b2, 0);
                    a3 = v_f8_mac_acc32_b(xv3, w0a, a3, 0); b3 = v_f8_mac_acc32_b(xv3, w0b, b3, 0);
                    w0a = v_f8_ld_tnsr_b(wa0, w_down_f8, SW_L0CS);
                    w0b = v_f8_ld_tnsr_b(wb0, w_down_f8, SW_L0CS);

                    x0[0] = k + 256; x1[0] = k + 256; x2[0] = k + 256; x3[0] = k + 256;
                    xv0 = v_f8_ld_tnsr_b(x0, hn_f8);
                    xv1 = v_f8_ld_tnsr_b(x1, hn_f8);
                    xv2 = v_f8_ld_tnsr_b(x2, hn_f8);
                    xv3 = v_f8_ld_tnsr_b(x3, hn_f8);
                    wa1[0] = k + 768; wb1[0] = k + 768;
                    a0 = v_f8_mac_acc32_b(xv0, w1a, a0, 0); b0 = v_f8_mac_acc32_b(xv0, w1b, b0, 0);
                    a1 = v_f8_mac_acc32_b(xv1, w1a, a1, 0); b1 = v_f8_mac_acc32_b(xv1, w1b, b1, 0);
                    a2 = v_f8_mac_acc32_b(xv2, w1a, a2, 0); b2 = v_f8_mac_acc32_b(xv2, w1b, b2, 0);
                    a3 = v_f8_mac_acc32_b(xv3, w1a, a3, 0); b3 = v_f8_mac_acc32_b(xv3, w1b, b3, 0);
                    w1a = v_f8_ld_tnsr_b(wa1, w_down_f8, SW_L0CS);
                    w1b = v_f8_ld_tnsr_b(wb1, w_down_f8, SW_L0CS);
                }
                {
                    const int k = K - 512;
                    int5 x0 = {k, 0, 0, 0, 0}, x1 = {k, 1, 0, 0, 0}, x2 = {k, 2, 0, 0, 0}, x3 = {k, 3, 0, 0, 0};
                    minifloat256 xv0 = v_f8_ld_tnsr_b(x0, hn_f8), xv1 = v_f8_ld_tnsr_b(x1, hn_f8);
                    minifloat256 xv2 = v_f8_ld_tnsr_b(x2, hn_f8), xv3 = v_f8_ld_tnsr_b(x3, hn_f8);
                    a0 = v_f8_mac_acc32_b(xv0, w0a, a0, 0); b0 = v_f8_mac_acc32_b(xv0, w0b, b0, 0);
                    a1 = v_f8_mac_acc32_b(xv1, w0a, a1, 0); b1 = v_f8_mac_acc32_b(xv1, w0b, b1, 0);
                    a2 = v_f8_mac_acc32_b(xv2, w0a, a2, 0); b2 = v_f8_mac_acc32_b(xv2, w0b, b2, 0);
                    a3 = v_f8_mac_acc32_b(xv3, w0a, a3, 0); b3 = v_f8_mac_acc32_b(xv3, w0b, b3, 0);
                    x0[0] = k + 256; x1[0] = k + 256; x2[0] = k + 256; x3[0] = k + 256;
                    xv0 = v_f8_ld_tnsr_b(x0, hn_f8); xv1 = v_f8_ld_tnsr_b(x1, hn_f8);
                    xv2 = v_f8_ld_tnsr_b(x2, hn_f8); xv3 = v_f8_ld_tnsr_b(x3, hn_f8);
                    a0 = v_f8_mac_acc32_b(xv0, w1a, a0, 0); b0 = v_f8_mac_acc32_b(xv0, w1b, b0, 0);
                    a1 = v_f8_mac_acc32_b(xv1, w1a, a1, 0); b1 = v_f8_mac_acc32_b(xv1, w1b, b1, 0);
                    a2 = v_f8_mac_acc32_b(xv2, w1a, a2, 0); b2 = v_f8_mac_acc32_b(xv2, w1b, b2, 0);
                    a3 = v_f8_mac_acc32_b(xv3, w1a, a3, 0); b3 = v_f8_mac_acc32_b(xv3, w1b, b3, 0);
                }
                float64 sa0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), sa1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 sa2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), sa3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                Q4HCDV_SUM64_4(sa0, sa1, sa2, sa3);
                float64 sb0 = (b0.v1 + b0.v2) + (b0.v3 + b0.v4), sb1 = (b1.v1 + b1.v2) + (b1.v3 + b1.v4);
                float64 sb2 = (b2.v1 + b2.v2) + (b2.v3 + b2.v4), sb3 = (b3.v1 + b3.v2) + (b3.v3 + b3.v4);
                Q4HCDV_SUM64_4(sb0, sb1, sb2, sb3);

                int5 wsa = {ra, 0, 0, 0, 0}, wsb = {rb, 0, 0, 0, 0};
                const float ws_a = s_f32_ld_g((__global__ float*)gen_addr(wsa, w_down_s));
                const float ws_b = s_f32_ld_g((__global__ float*)gen_addr(wsb, w_down_s));
                sa0 *= (float64)(ws_a * hsc0); sa1 *= (float64)(ws_a * hsc1);
                sa2 *= (float64)(ws_a * hsc2); sa3 *= (float64)(ws_a * hsc3);
                sb0 *= (float64)(ws_b * hsc0); sb1 *= (float64)(ws_b * hsc1);
                sb2 *= (float64)(ws_b * hsc2); sb3 *= (float64)(ws_b * hsc3);
                if (pair == 0) {
                    p1_0 = sa0; p1_1 = sa1; p1_2 = sa2; p1_3 = sa3;
                    p2_0 = sb0; p2_1 = sb1; p2_2 = sb2; p2_3 = sb3;
                } else {
                    p1_0 = v_f32_sel_eq_i32_b(ilanes, 0, p1_0, sa0); p1_1 = v_f32_sel_eq_i32_b(ilanes, 0, p1_1, sa1);
                    p1_2 = v_f32_sel_eq_i32_b(ilanes, 0, p1_2, sa2); p1_3 = v_f32_sel_eq_i32_b(ilanes, 0, p1_3, sa3);
                    p2_0 = v_f32_sel_eq_i32_b(ilanes, 0, p2_0, sb0); p2_1 = v_f32_sel_eq_i32_b(ilanes, 0, p2_1, sb1);
                    p2_2 = v_f32_sel_eq_i32_b(ilanes, 0, p2_2, sb2); p2_3 = v_f32_sel_eq_i32_b(ilanes, 0, p2_3, sb3);
                }
            }
            Q4HCDV_SILU_QTR_STORE(p1_0, p2_0, r0, 0);
            Q4HCDV_SILU_QTR_STORE(p1_1, p2_1, r0, 1);
            Q4HCDV_SILU_QTR_STORE(p1_2, p2_2, r0, 2);
            Q4HCDV_SILU_QTR_STORE(p1_3, p2_3, r0, 3);
        }
        return;
    }

    // General T (6, 8, 16): process chunks of up to 8 tokens, 1 row x 8 tokens = 32 VRF + 4-deep weight prefetch (0 spills!)
    #pragma loop_unroll(1)
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = ((T - t0) < 8) ? (T - t0) : 8;
        const int i0 = t0 + 0;
        const int i1 = (nt > 1) ? (t0 + 1) : i0;
        const int i2 = (nt > 2) ? (t0 + 2) : i0;
        const int i3 = (nt > 3) ? (t0 + 3) : i0;
        const int i4 = (nt > 4) ? (t0 + 4) : i0;
        const int i5 = (nt > 5) ? (t0 + 5) : i0;
        const int i6 = (nt > 6) ? (t0 + 6) : i0;
        const int i7 = (nt > 7) ? (t0 + 7) : i0;
        const float h0 = q4hcdv_hsc[i0], h1 = q4hcdv_hsc[i1], h2 = q4hcdv_hsc[i2], h3 = q4hcdv_hsc[i3];
        const float h4 = q4hcdv_hsc[i4], h5 = q4hcdv_hsc[i5], h6 = q4hcdv_hsc[i6], h7 = q4hcdv_hsc[i7];

        #pragma loop_unroll(1)
        for (int q = start[0]; q < end[0]; ++q) {
            const int r0 = q << 2;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                const int rr = r0 + dr;
                int5 wc0 = {0, rr, 0, 0, 0}, wc1 = {256, rr, 0, 0, 0};
                int5 wc2 = {512, rr, 0, 0, 0}, wc3 = {768, rr, 0, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                float256 a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};

                #define Q4HCDV_STEP8(KOFF, WV, DO_LD, WCRD) do {                                    \
                    int5 _x0 = {(KOFF), i0, 0, 0, 0}, _x1 = {(KOFF), i1, 0, 0, 0};                  \
                    int5 _x2 = {(KOFF), i2, 0, 0, 0}, _x3 = {(KOFF), i3, 0, 0, 0};                  \
                    int5 _x4 = {(KOFF), i4, 0, 0, 0}, _x5 = {(KOFF), i5, 0, 0, 0};                  \
                    int5 _x6 = {(KOFF), i6, 0, 0, 0}, _x7 = {(KOFF), i7, 0, 0, 0};                  \
                    if (DO_LD) (WCRD)[0] += 1024;                                                   \
                    a0 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x0, hn_f8), (WV), a0, 0);                 \
                    a1 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x1, hn_f8), (WV), a1, 0);                 \
                    a2 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x2, hn_f8), (WV), a2, 0);                 \
                    a3 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x3, hn_f8), (WV), a3, 0);                 \
                    a4 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x4, hn_f8), (WV), a4, 0);                 \
                    a5 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x5, hn_f8), (WV), a5, 0);                 \
                    a6 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x6, hn_f8), (WV), a6, 0);                 \
                    a7 = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(_x7, hn_f8), (WV), a7, 0);                 \
                    if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);                   \
                } while (0)

                #pragma loop_unroll(1)
                for (int k = 0; k < K - 1024; k += 1024) {
                    Q4HCDV_STEP8(k +   0, w0, 1, wc0);
                    Q4HCDV_STEP8(k + 256, w1, 1, wc1);
                    Q4HCDV_STEP8(k + 512, w2, 1, wc2);
                    Q4HCDV_STEP8(k + 768, w3, 1, wc3);
                }
                {
                    const int k = K - 1024;
                    Q4HCDV_STEP8(k +   0, w0, 0, wc0);
                    Q4HCDV_STEP8(k + 256, w1, 0, wc1);
                    Q4HCDV_STEP8(k + 512, w2, 0, wc2);
                    Q4HCDV_STEP8(k + 768, w3, 0, wc3);
                }
                #undef Q4HCDV_STEP8

                float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                Q4HCDV_SUM64_4(s0, s1, s2, s3);
                float64 s4 = (a4.v1 + a4.v2) + (a4.v3 + a4.v4), s5 = (a5.v1 + a5.v2) + (a5.v3 + a5.v4);
                float64 s6 = (a6.v1 + a6.v2) + (a6.v3 + a6.v4), s7 = (a7.v1 + a7.v2) + (a7.v3 + a7.v4);
                Q4HCDV_SUM64_4(s4, s5, s6, s7);

                int5 wsc = {rr, 0, 0, 0, 0};
                const float ws = s_f32_ld_g((__global__ float*)gen_addr(wsc, w_down_s));
                s0 *= (float64)(ws * h0); s1 *= (float64)(ws * h1);
                s2 *= (float64)(ws * h2); s3 *= (float64)(ws * h3);
                s4 *= (float64)(ws * h4); s5 *= (float64)(ws * h5);
                s6 *= (float64)(ws * h6); s7 *= (float64)(ws * h7);

                if (dr == 0) {
                    q4hcdv_p1[0] = s0; q4hcdv_p1[1] = s1; q4hcdv_p1[2] = s2; q4hcdv_p1[3] = s3;
                    q4hcdv_p1[4] = s4; q4hcdv_p1[5] = s5; q4hcdv_p1[6] = s6; q4hcdv_p1[7] = s7;
                } else if (dr == 1) {
                    q4hcdv_p2[0] = s0; q4hcdv_p2[1] = s1; q4hcdv_p2[2] = s2; q4hcdv_p2[3] = s3;
                    q4hcdv_p2[4] = s4; q4hcdv_p2[5] = s5; q4hcdv_p2[6] = s6; q4hcdv_p2[7] = s7;
                } else if (dr == 2) {
                    q4hcdv_p1[0] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[0], s0);
                    q4hcdv_p1[1] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[1], s1);
                    q4hcdv_p1[2] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[2], s2);
                    q4hcdv_p1[3] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[3], s3);
                    q4hcdv_p1[4] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[4], s4);
                    q4hcdv_p1[5] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[5], s5);
                    q4hcdv_p1[6] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[6], s6);
                    q4hcdv_p1[7] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[7], s7);
                } else {
                    q4hcdv_p2[0] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[0], s0);
                    q4hcdv_p2[1] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[1], s1);
                    q4hcdv_p2[2] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[2], s2);
                    q4hcdv_p2[3] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[3], s3);
                    q4hcdv_p2[4] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[4], s4);
                    q4hcdv_p2[5] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[5], s5);
                    q4hcdv_p2[6] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[6], s6);
                    q4hcdv_p2[7] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p2[7], s7);
                }
            }
            for (int lt = 0; lt < nt; ++lt) {
                Q4HCDV_SILU_QTR_STORE(q4hcdv_p1[lt], q4hcdv_p2[lt], r0, t0 + lt);
            }
        }
    }
}
