// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Batched (T=4, 6, 8, 16) Pure-FP8 Fused HC Down [256, 8192] + silu(0.25*x) -> BF16 hc_d1 (V13b!).
// Breakthroughs:
//   1. volatile VLM hn_f8 cache (64 KiB) stops LLVM LICM hoisting -> ZERO VRF spills!
//   2. Balanced [24] grid (1 work item/TPC: tid 0..15 -> 12 rows, tid 16..23 -> 8 rows).
//   3. Zero-spill specialized loops: T==4 (1x4, 8-deep w0..w7 = 25 VRF), T==6 (1x6, 4-deep = 29 VRF), T>=8 (1x8, 4-deep = 37 VRF)!
//   4. Identical k=0..8191 reduction order across ALL T -> 1.000000 bit-exact V4vV8 and V8vV16 parity!
// Index space: [24] (1 work item/TPC). Params: none.
#include "ink_math_gaudi2.h"

#define Q4HCDV_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define Q4HCDV_SUM64_4(X0, X1, X2, X3) do {                                                         \
    const uchar256 _c4 = q4hcdv_sh[0], _c2 = q4hcdv_sh[1], _c1 = q4hcdv_sh[2];                      \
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
    (X0) += v_f32_shuffle_b((X0), _c4, 0, (X0)); (X1) += v_f32_shuffle_b((X1), _c4, 0, (X1));       \
    (X2) += v_f32_shuffle_b((X2), _c4, 0, (X2)); (X3) += v_f32_shuffle_b((X3), _c4, 0, (X3));       \
    (X0) += v_f32_shuffle_b((X0), _c2, 0, (X0)); (X1) += v_f32_shuffle_b((X1), _c2, 0, (X1));       \
    (X2) += v_f32_shuffle_b((X2), _c2, 0, (X2)); (X3) += v_f32_shuffle_b((X3), _c2, 0, (X3));       \
    (X0) += v_f32_shuffle_b((X0), _c1, 0, (X0)); (X1) += v_f32_shuffle_b((X1), _c1, 0, (X1));       \
    (X2) += v_f32_shuffle_b((X2), _c1, 0, (X2)); (X3) += v_f32_shuffle_b((X3), _c1, 0, (X3));       \
} while (0)

#define Q4HCDV_SILU_QTR_STORE(P1, P2, R0, TOK) do {                                                 \
    float64_pair_t _p = {(P1), (P2)};                                                               \
    const float64 _q1 = _p.v1 * 0.25f, _q2 = _p.v2 * 0.25f;                                         \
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

__local__ float                 q4hcdv_hsc[16];
volatile __local__ uchar256     q4hcdv_sh[3];    // 0.75 KiB VLM
volatile __local__ float64      q4hcdv_p1[8];    // 2 KiB VLM
volatile __local__ float64      q4hcdv_p2[8];    // 2 KiB VLM
volatile __local__ minifloat256 q4hcdv_x[256];   // 64 KiB VLM (volatile stops LLVM LICM hoisting -> 0 VRF spills!)

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s, tensor hc_d1)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;
    const int T   = get_dim_size(hn_f8, 1);  // 4, 6, 8, 16

    const int q0    = (tid < 16) ? (tid * 3) : (48 + (tid - 16) * 2);
    const int q_end = q0 + ((tid < 16) ? 3 : 2);

    {
        const uint64 l8  = read_lane_id_4b_b() & 7u;
        const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        q4hcdv_sh[0] = *((uchar256*)&c4u);
        q4hcdv_sh[1] = *((uchar256*)&c2u);
        q4hcdv_sh[2] = *((uchar256*)&c1u);
    }

    for (int t = 0; t < T; ++t) {
        int5 scc = {0, t, 0, 0, 0};
        q4hcdv_hsc[t] = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc));
    }

    if (T == 4) {
        // 1 row x 4 tokens with 8-deep weight prefetch (w0..w7 = 2 KiB in flight, 25 VRF = 0 spills!)
        #pragma loop_unroll(1)
        for (int kv = 0; kv < 32; ++kv) {
            const int k = kv << 8, xb = kv << 2;
            int5 x0 = {k, 0, 0, 0, 0}, x1 = {k, 1, 0, 0, 0}, x2 = {k, 2, 0, 0, 0}, x3 = {k, 3, 0, 0, 0};
            q4hcdv_x[xb + 0] = v_f8_ld_tnsr_b(x0, hn_f8); q4hcdv_x[xb + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
            q4hcdv_x[xb + 2] = v_f8_ld_tnsr_b(x2, hn_f8); q4hcdv_x[xb + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
        }
        const float h0 = q4hcdv_hsc[0], h1 = q4hcdv_hsc[1], h2 = q4hcdv_hsc[2], h3 = q4hcdv_hsc[3];
        #pragma loop_unroll(1)
        for (int q = q0; q < q_end; ++q) {
            const int r0 = q << 2;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                const int rr = r0 + dr;
                int5 wc0 = {0, rr, 0, 0, 0}, wc1 = {256, rr, 0, 0, 0}, wc2 = {512, rr, 0, 0, 0}, wc3 = {768, rr, 0, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                wc0[0] = 1024; wc1[0] = 1280; wc2[0] = 1536; wc3[0] = 1792;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                #define Q4HCDV_S4(XB, WV, DO_LD, WCRD) do {                                         \
                    if (DO_LD) (WCRD)[0] += 1024;                                                   \
                    a0 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 0], (WV), a0, 0);                         \
                    a1 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 1], (WV), a1, 0);                         \
                    a2 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 2], (WV), a2, 0);                         \
                    a3 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 3], (WV), a3, 0);                         \
                    if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);                   \
                } while (0)
                #pragma loop_unroll(1)
                for (int kv = 0; kv < 24; kv += 8) {
                    const int xb = kv << 2;
                    Q4HCDV_S4(xb +  0, w0, 1, wc0); Q4HCDV_S4(xb +  4, w1, 1, wc1);
                    Q4HCDV_S4(xb +  8, w2, 1, wc2); Q4HCDV_S4(xb + 12, w3, 1, wc3);
                    Q4HCDV_S4(xb + 16, w4, 1, wc0); Q4HCDV_S4(xb + 20, w5, 1, wc1);
                    Q4HCDV_S4(xb + 24, w6, 1, wc2); Q4HCDV_S4(xb + 28, w7, 1, wc3);
                }
                Q4HCDV_S4( 96, w0, 0, wc0); Q4HCDV_S4(100, w1, 0, wc1);
                Q4HCDV_S4(104, w2, 0, wc2); Q4HCDV_S4(108, w3, 0, wc3);
                Q4HCDV_S4(112, w4, 0, wc0); Q4HCDV_S4(116, w5, 0, wc1);
                Q4HCDV_S4(120, w6, 0, wc2); Q4HCDV_S4(124, w7, 0, wc3);
                #undef Q4HCDV_S4

                float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                Q4HCDV_SUM64_4(s0, s1, s2, s3);
                int5 wsc = {rr, 0, 0, 0, 0};
                const float ws = s_f32_ld_g((__global__ float*)gen_addr(wsc, w_down_s));
                s0 *= (float64)(ws * h0); s1 *= (float64)(ws * h1);
                s2 *= (float64)(ws * h2); s3 *= (float64)(ws * h3);
                if (dr == 0) {
                    q4hcdv_p1[0]=s0; q4hcdv_p1[1]=s1; q4hcdv_p1[2]=s2; q4hcdv_p1[3]=s3;
                } else if (dr == 1) {
                    q4hcdv_p2[0]=s0; q4hcdv_p2[1]=s1; q4hcdv_p2[2]=s2; q4hcdv_p2[3]=s3;
                } else if (dr == 2) {
                    const int64 ilanes = (int64)read_lane_id_4b_b();
                    q4hcdv_p1[0]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[0],s0); q4hcdv_p1[1]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[1],s1);
                    q4hcdv_p1[2]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[2],s2); q4hcdv_p1[3]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[3],s3);
                } else {
                    const int64 ilanes = (int64)read_lane_id_4b_b();
                    q4hcdv_p2[0]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[0],s0); q4hcdv_p2[1]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[1],s1);
                    q4hcdv_p2[2]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[2],s2); q4hcdv_p2[3]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[3],s3);
                }
            }
            for (int lt = 0; lt < 4; ++lt) { Q4HCDV_SILU_QTR_STORE(q4hcdv_p1[lt], q4hcdv_p2[lt], r0, lt); }
        }
        return;
    }

    if (T == 6) {
        // 1 row x 6 tokens with 4-deep weight prefetch (29 VRF = 0 spills!)
        #pragma loop_unroll(1)
        for (int kv = 0; kv < 32; ++kv) {
            const int k = kv << 8, xb = kv * 6;
            int5 x0 = {k, 0, 0, 0, 0}, x1 = {k, 1, 0, 0, 0}, x2 = {k, 2, 0, 0, 0};
            int5 x3 = {k, 3, 0, 0, 0}, x4 = {k, 4, 0, 0, 0}, x5 = {k, 5, 0, 0, 0};
            q4hcdv_x[xb + 0] = v_f8_ld_tnsr_b(x0, hn_f8); q4hcdv_x[xb + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
            q4hcdv_x[xb + 2] = v_f8_ld_tnsr_b(x2, hn_f8); q4hcdv_x[xb + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
            q4hcdv_x[xb + 4] = v_f8_ld_tnsr_b(x4, hn_f8); q4hcdv_x[xb + 5] = v_f8_ld_tnsr_b(x5, hn_f8);
        }
        const float h0 = q4hcdv_hsc[0], h1 = q4hcdv_hsc[1], h2 = q4hcdv_hsc[2];
        const float h3 = q4hcdv_hsc[3], h4 = q4hcdv_hsc[4], h5 = q4hcdv_hsc[5];
        #pragma loop_unroll(1)
        for (int q = q0; q < q_end; ++q) {
            const int r0 = q << 2;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                const int rr = r0 + dr;
                int5 wc0 = {0, rr, 0, 0, 0}, wc1 = {256, rr, 0, 0, 0}, wc2 = {512, rr, 0, 0, 0}, wc3 = {768, rr, 0, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
                #define Q4HCDV_S6(XB, WV, DO_LD, WCRD) do {                                         \
                    if (DO_LD) (WCRD)[0] += 1024;                                                   \
                    a0 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 0], (WV), a0, 0);                         \
                    a1 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 1], (WV), a1, 0);                         \
                    a2 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 2], (WV), a2, 0);                         \
                    a3 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 3], (WV), a3, 0);                         \
                    a4 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 4], (WV), a4, 0);                         \
                    a5 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 5], (WV), a5, 0);                         \
                    if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);                   \
                } while (0)
                #pragma loop_unroll(1)
                for (int kv = 0; kv < 28; kv += 4) {
                    const int xb = kv * 6;
                    Q4HCDV_S6(xb +  0, w0, 1, wc0); Q4HCDV_S6(xb +  6, w1, 1, wc1);
                    Q4HCDV_S6(xb + 12, w2, 1, wc2); Q4HCDV_S6(xb + 18, w3, 1, wc3);
                }
                Q4HCDV_S6(168, w0, 0, wc0); Q4HCDV_S6(174, w1, 0, wc1);
                Q4HCDV_S6(180, w2, 0, wc2); Q4HCDV_S6(186, w3, 0, wc3);
                #undef Q4HCDV_S6

                float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                float64 s4 = (a4.v1 + a4.v2) + (a4.v3 + a4.v4), s5 = (a5.v1 + a5.v2) + (a5.v3 + a5.v4);
                float64 s6 = 0.0f, s7 = 0.0f;
                Q4HCDV_SUM64_4(s0, s1, s2, s3);
                Q4HCDV_SUM64_4(s4, s5, s6, s7);
                int5 wsc = {rr, 0, 0, 0, 0};
                const float ws = s_f32_ld_g((__global__ float*)gen_addr(wsc, w_down_s));
                s0 *= (float64)(ws * h0); s1 *= (float64)(ws * h1); s2 *= (float64)(ws * h2);
                s3 *= (float64)(ws * h3); s4 *= (float64)(ws * h4); s5 *= (float64)(ws * h5);
                if (dr == 0) {
                    q4hcdv_p1[0]=s0; q4hcdv_p1[1]=s1; q4hcdv_p1[2]=s2; q4hcdv_p1[3]=s3; q4hcdv_p1[4]=s4; q4hcdv_p1[5]=s5;
                } else if (dr == 1) {
                    q4hcdv_p2[0]=s0; q4hcdv_p2[1]=s1; q4hcdv_p2[2]=s2; q4hcdv_p2[3]=s3; q4hcdv_p2[4]=s4; q4hcdv_p2[5]=s5;
                } else if (dr == 2) {
                    const int64 ilanes = (int64)read_lane_id_4b_b();
                    q4hcdv_p1[0]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[0],s0); q4hcdv_p1[1]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[1],s1);
                    q4hcdv_p1[2]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[2],s2); q4hcdv_p1[3]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[3],s3);
                    q4hcdv_p1[4]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[4],s4); q4hcdv_p1[5]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p1[5],s5);
                } else {
                    const int64 ilanes = (int64)read_lane_id_4b_b();
                    q4hcdv_p2[0]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[0],s0); q4hcdv_p2[1]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[1],s1);
                    q4hcdv_p2[2]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[2],s2); q4hcdv_p2[3]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[3],s3);
                    q4hcdv_p2[4]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[4],s4); q4hcdv_p2[5]=v_f32_sel_eq_i32_b(ilanes,0,q4hcdv_p2[5],s5);
                }
            }
            for (int lt = 0; lt < 6; ++lt) { Q4HCDV_SILU_QTR_STORE(q4hcdv_p1[lt], q4hcdv_p2[lt], r0, lt); }
        }
        return;
    }

    // General T (8, 16, ...): chunks of 8 tokens, 1 row x 8 tokens + 4-deep weight SWP + volatile VLM (0 spills!)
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
        for (int kv = 0; kv < 32; ++kv) {
            const int k = kv << 8, xb = kv << 3;
            int5 x0={k,i0,0,0,0}, x1={k,i1,0,0,0}, x2={k,i2,0,0,0}, x3={k,i3,0,0,0};
            int5 x4={k,i4,0,0,0}, x5={k,i5,0,0,0}, x6={k,i6,0,0,0}, x7={k,i7,0,0,0};
            q4hcdv_x[xb + 0] = v_f8_ld_tnsr_b(x0, hn_f8); q4hcdv_x[xb + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
            q4hcdv_x[xb + 2] = v_f8_ld_tnsr_b(x2, hn_f8); q4hcdv_x[xb + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
            q4hcdv_x[xb + 4] = v_f8_ld_tnsr_b(x4, hn_f8); q4hcdv_x[xb + 5] = v_f8_ld_tnsr_b(x5, hn_f8);
            q4hcdv_x[xb + 6] = v_f8_ld_tnsr_b(x6, hn_f8); q4hcdv_x[xb + 7] = v_f8_ld_tnsr_b(x7, hn_f8);
        }

        #pragma loop_unroll(1)
        for (int q = q0; q < q_end; ++q) {
            const int r0 = q << 2;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                const int rr = r0 + dr;
                int5 wc0 = {0, rr, 0, 0, 0}, wc1 = {256, rr, 0, 0, 0}, wc2 = {512, rr, 0, 0, 0}, wc3 = {768, rr, 0, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                float256 a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};

                #define Q4HCDV_STEP8(XB, WV, DO_LD, WCRD) do {                                      \
                    if (DO_LD) (WCRD)[0] += 1024;                                                   \
                    a0 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 0], (WV), a0, 0);                         \
                    a1 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 1], (WV), a1, 0);                         \
                    a2 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 2], (WV), a2, 0);                         \
                    a3 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 3], (WV), a3, 0);                         \
                    a4 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 4], (WV), a4, 0);                         \
                    a5 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 5], (WV), a5, 0);                         \
                    a6 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 6], (WV), a6, 0);                         \
                    a7 = v_f8_mac_acc32_b(q4hcdv_x[(XB) + 7], (WV), a7, 0);                         \
                    if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);                   \
                } while (0)

                #pragma loop_unroll(1)
                for (int kv = 0; kv < 28; kv += 4) {
                    const int xb = kv << 3;
                    Q4HCDV_STEP8(xb +  0, w0, 1, wc0);
                    Q4HCDV_STEP8(xb +  8, w1, 1, wc1);
                    Q4HCDV_STEP8(xb + 16, w2, 1, wc2);
                    Q4HCDV_STEP8(xb + 24, w3, 1, wc3);
                }
                Q4HCDV_STEP8(224, w0, 0, wc0);
                Q4HCDV_STEP8(232, w1, 0, wc1);
                Q4HCDV_STEP8(240, w2, 0, wc2);
                Q4HCDV_STEP8(248, w3, 0, wc3);
                #undef Q4HCDV_STEP8

                float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                float64 s4 = (a4.v1 + a4.v2) + (a4.v3 + a4.v4), s5 = (a5.v1 + a5.v2) + (a5.v3 + a5.v4);
                float64 s6 = (a6.v1 + a6.v2) + (a6.v3 + a6.v4), s7 = (a7.v1 + a7.v2) + (a7.v3 + a7.v4);
                Q4HCDV_SUM64_4(s0, s1, s2, s3);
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
                    const int64 ilanes = (int64)read_lane_id_4b_b();
                    q4hcdv_p1[0] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[0], s0);
                    q4hcdv_p1[1] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[1], s1);
                    q4hcdv_p1[2] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[2], s2);
                    q4hcdv_p1[3] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[3], s3);
                    q4hcdv_p1[4] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[4], s4);
                    q4hcdv_p1[5] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[5], s5);
                    q4hcdv_p1[6] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[6], s6);
                    q4hcdv_p1[7] = v_f32_sel_eq_i32_b(ilanes, 0, q4hcdv_p1[7], s7);
                } else {
                    const int64 ilanes = (int64)read_lane_id_4b_b();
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
