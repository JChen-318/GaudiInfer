// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 4-Way Quarter-Split Fused Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU+Quant+Down!
// Breakthroughs:
//   1. Splits each expert into 4 independent 128-dim intermediate quarters (fb = 0..3) across 24 TPCs:
//      - 4x finer load balancing (e.g. U=30 -> 120 quarters / 24 TPCs = exact 5/TPC vs qmax=8!).
//      - ZERO duplicate expert weight reads for m=3/4 (replaces use_m2_only weight duplication!).
//   2. Eliminates ALL 40 up->dn SOB barriers, 40 TPC launches, double straggler amplification, and w2 VLM accumulation!
//   3. Zero-polling self-RMW fence (aso + RMW_SET on per-TPC private SRAM line) 100% hidden behind w2 HBM preload!
//   4. Writes exact FP32 partial sums ys_part [2048, 4, 8, V] in SRAM -> q4m_moe_combine_p4 sums in exact IEEE-754 order
//      -> 100.000000% bit-identical to split q4m_moe_up + q4m_moe_dn!
// Tensors (dim 0 fastest):
//   0:  x_f8      f8   [2048, V]
//   1:  x_sc      f32  [64, V]
//   2:  u_m4      i32  [33, 24]         (plan_mode=5 quarter-split 24-TPC LPT queue)
//   3:  u_exp     i32  [MAX_U+1]
//   4:  u_tok     i32  [MAX_M, MAX_U]   (tok | (slot << 8))
//   5:  w13_q     f8   [1024, 2048, E]
//   6:  w13_s     f32  [128, E]         (8 * 16 flattened)
//   7:  w2_q      f8   [2048, 512, E]
//   8:  w2_s      f32  [64, E]          (16 * 4 flattened)
//   9:  act_priv  f8   [256, 4, 24]     (24 KiB SRAM, per-TPC private 128B act_f8)
//  10:  sc_priv   f32  [64, 4, 24]      (24 KiB SRAM, per-TPC private act_sc)
//  11:  self_sync i32  [64, 24]         (6 KiB SRAM, zeroed at init / restore_sram_weights)
//  12:  ys_part   f32  [2048, 4, 8, V]  (SRAM FP32 partial sums for fb = 0..3)
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define F4_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float            f4_exs[4];
volatile __local__ float64 f4_wraw[2];
volatile __local__ float64 f4_w2s;
volatile __local__ float64 f4_vlm[16];  // 4 tokens x 4 float64 = 4 KiB VLM

static inline minifloat f4_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 f4_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, F4_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, F4_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, F4_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, F4_ALL_DG, wsv);
}

static inline unsigned int f4_mk_mask(int lane16) {
    return (unsigned int)((lane16 & 7) | ((lane16 & 8) << 2) | 0x80) * 0x01010101u;
}

static inline float64 f4_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

static inline void f4_prefetch_x(tensor x_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
    #pragma loop_unroll(8)
    for (int pf = 0; pf < 8; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_f8));
        pc[0] += 256;
    }
}

static inline float64 f4_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, F4_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, F4_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 f4_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline void f4_swiglu_quant_1(int ei, int tid, tensor act_priv, tensor sc_priv) {
    const int ba = ei << 2;
    const float64 xs = (float64)f4_exs[ei];
    const float64_pair_t gp = {f4_vlm[ba + 0] * xs, f4_vlm[ba + 2] * xs};
    const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp));
    const float64 c1 = v_f32_max_b(-v_f32_abs_b(gf.v1), -87.0f), c2 = v_f32_max_b(-v_f32_abs_b(gf.v2), -87.0f);
    const float64 t1 = c1 * 1.4426950408889634f, t2 = c2 * 1.4426950408889634f;
    const int64   n1 = v_convert_f32_to_i32_b(t1, SW_RHNE), n2 = v_convert_f32_to_i32_b(t2, SW_RHNE);
    const float64 f1 = t1 - v_convert_i32_to_f32_b(n1, 0), f2 = t2 - v_convert_i32_to_f32_b(n2, 0);
    const float64 k0 = (float64)0.0096181291f, k1 = (float64)0.0555041087f, k2 = (float64)0.2402265070f;
    const float64 k3 = (float64)0.6931471806f, k4 = (float64)1.0f, two = (float64)2.0f;
    float64 p1 = v_f32_mac_b(0.0013333558f, f1, k0), p2 = v_f32_mac_b(0.0013333558f, f2, k0);
    p1 = v_f32_mac_b(p1, f1, k1); p2 = v_f32_mac_b(p2, f2, k1);
    p1 = v_f32_mac_b(p1, f1, k2); p2 = v_f32_mac_b(p2, f2, k2);
    p1 = v_f32_mac_b(p1, f1, k3); p2 = v_f32_mac_b(p2, f2, k3);
    p1 = v_f32_mac_b(p1, f1, k4); p2 = v_f32_mac_b(p2, f2, k4);
    const float64 e1 = p1 * as_float64((n1 + 127) << 23), e2 = p2 * as_float64((n2 + 127) << 23);
    const float64 d1 = 1.0f + e1, d2 = 1.0f + e2;
    const float64 nd1 = -d1, nd2 = -d2;
    float64 r1 = as_float64((int64)0x7ef311c3 - as_int64(d1)), r2 = as_float64((int64)0x7ef311c3 - as_int64(d2));
    r1 = r1 * v_f32_mac_b(nd1, r1, two); r2 = r2 * v_f32_mac_b(nd2, r2, two);
    r1 = r1 * v_f32_mac_b(nd1, r1, two); r2 = r2 * v_f32_mac_b(nd2, r2, two);
    r1 = r1 * v_f32_mac_b(nd1, r1, two); r2 = r2 * v_f32_mac_b(nd2, r2, two);
    const float64_pair_t up = {f4_vlm[ba + 1] * xs, f4_vlm[ba + 3] * xs};
    const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up));
    const float64 y1 = (gf.v1 * v_f32_sel_less_f32_b(gf.v1, 0.0f, e1 * r1, r1)) * uf.v1;
    const float64 y2 = (gf.v2 * v_f32_sel_less_f32_b(gf.v2, 0.0f, e2 * r2, r2)) * uf.v2;
    const float64 mx = f4_max64(v_f32_max_b(v_f32_abs_b(y1), v_f32_abs_b(y2)));
    const float64 scv = (mx + 1e-8f) * (1.0f / 240.0f);
    const float64 nsc = -scv;
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
    inv = inv * v_f32_mac_b(nsc, inv, two);
    inv = inv * v_f32_mac_b(nsc, inv, two);
    inv = inv * v_f32_mac_b(nsc, inv, two);
    const float64_pair_t qr = {y1 * inv, y2 * inv};
    int5 oc = {0, ei, tid, 0, 0};
    v_f8_st_tnsr(oc, act_priv, f4_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr)));
    v_f32_st_tnsr_partial(oc, sc_priv, scv, 0, 0);
}

#define F4_VLM_MAC4(BASE, B, SG, SU) do {                                                          \
        float64 _t0 = f4_vlm[(BASE) + 0], _t1 = f4_vlm[(BASE) + 1];                                \
        float64 _t2 = f4_vlm[(BASE) + 2], _t3 = f4_vlm[(BASE) + 3];                                \
        f4_vlm[(BASE) + 0] = v_f32_mac_b((B).v1, (SG), _t0);                                       \
        f4_vlm[(BASE) + 1] = v_f32_mac_b((B).v2, (SU), _t1);                                       \
        f4_vlm[(BASE) + 2] = v_f32_mac_b((B).v3, (SG), _t2);                                       \
        f4_vlm[(BASE) + 3] = v_f32_mac_b((B).v4, (SU), _t3);                                       \
    } while (0)

// ---- w13 1-quarter (256 cols) high-MLP macros ----
#define F4_W13_M1_S4(WA, WB, WC, WD, PV, DO_W) do {                                                \
        if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; }                              \
        b0 = v_f8_mac_acc32_b((WA), f4_b2f8((PV)),       b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), f4_b2f8((PV) >> 8),  b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), f4_b2f8((PV) >> 16), b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), f4_b2f8((PV) >> 24), b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS); \
    } while (0)

#define F4_W13_M2_S4(WA, WB, WC, WD, PA, PB, DO_W) do {                                            \
        if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; }                              \
        const minifloat _a0 = f4_b2f8((PA)),       _b0 = f4_b2f8((PB));                            \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS); \
        const minifloat _a1 = f4_b2f8((PA) >> 8),  _b1 = f4_b2f8((PB) >> 8);                       \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS); \
        const minifloat _a2 = f4_b2f8((PA) >> 16), _b2 = f4_b2f8((PB) >> 16);                      \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS); \
        const minifloat _a3 = f4_b2f8((PA) >> 24), _b3 = f4_b2f8((PB) >> 24);                      \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS); \
    } while (0)

#define F4_W13_M3_S4(WA, WB, WC, WD, P0, P1, P2, DO_W) do {                                        \
        if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; }                              \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2);                                     \
        b0 = v_f8_mac_acc32_b((WA), f4_b2f8(_q0),       b0, 0); b1 = v_f8_mac_acc32_b((WA), f4_b2f8(_q1),       b1, 0); \
        b2 = v_f8_mac_acc32_b((WA), f4_b2f8(_q2),       b2, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), f4_b2f8(_q0 >> 8),  b0, 0); b1 = v_f8_mac_acc32_b((WB), f4_b2f8(_q1 >> 8),  b1, 0); \
        b2 = v_f8_mac_acc32_b((WB), f4_b2f8(_q2 >> 8),  b2, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), f4_b2f8(_q0 >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), f4_b2f8(_q1 >> 16), b1, 0); \
        b2 = v_f8_mac_acc32_b((WC), f4_b2f8(_q2 >> 16), b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), f4_b2f8(_q0 >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), f4_b2f8(_q1 >> 24), b1, 0); \
        b2 = v_f8_mac_acc32_b((WD), f4_b2f8(_q2 >> 24), b2, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS); \
    } while (0)

#define F4_W13_M4_S4(WA, WB, WC, WD, P0, P1, P2, P3, DO_W) do {                                    \
        if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; }                              \
        const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3);                         \
        b0 = v_f8_mac_acc32_b((WA), f4_b2f8(_q0),       b0, 0); b1 = v_f8_mac_acc32_b((WA), f4_b2f8(_q1),       b1, 0); \
        b2 = v_f8_mac_acc32_b((WA), f4_b2f8(_q2),       b2, 0); b3 = v_f8_mac_acc32_b((WA), f4_b2f8(_q3),       b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), f4_b2f8(_q0 >> 8),  b0, 0); b1 = v_f8_mac_acc32_b((WB), f4_b2f8(_q1 >> 8),  b1, 0); \
        b2 = v_f8_mac_acc32_b((WB), f4_b2f8(_q2 >> 8),  b2, 0); b3 = v_f8_mac_acc32_b((WB), f4_b2f8(_q3 >> 8),  b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), f4_b2f8(_q0 >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), f4_b2f8(_q1 >> 16), b1, 0); \
        b2 = v_f8_mac_acc32_b((WC), f4_b2f8(_q2 >> 16), b2, 0); b3 = v_f8_mac_acc32_b((WC), f4_b2f8(_q3 >> 16), b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), f4_b2f8(_q0 >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), f4_b2f8(_q1 >> 24), b1, 0); \
        b2 = v_f8_mac_acc32_b((WD), f4_b2f8(_q2 >> 24), b2, 0); b3 = v_f8_mac_acc32_b((WD), f4_b2f8(_q3 >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS); \
    } while (0)

// ---- w2 1-quarter (KB=1, 128 K-steps) high-MLP macros (ZERO VLM!) ----
#define F4_W2_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                 \
        if (DO_W) { d0[1] += 1; d1[1] += 1; d2[1] += 1; d3[1] += 1; }                              \
        const minifloat _x = f4_b2f8((XV));                                                        \
        b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS); \
    } while (0)

#define F4_W2_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                             \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = f4_b2f8((PA)),       _b0 = f4_b2f8((PB));                            \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        const minifloat _a1 = f4_b2f8((PA) >> 8),  _b1 = f4_b2f8((PB) >> 8);                       \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        const minifloat _a2 = f4_b2f8((PA) >> 16), _b2 = f4_b2f8((PB) >> 16);                      \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        const minifloat _a3 = f4_b2f8((PA) >> 24), _b3 = f4_b2f8((PB) >> 24);                      \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define F4_W2_M3_P2(P0, P1, P2, DO_W) do {                                                         \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = f4_b2f8((P0)),       _x10 = f4_b2f8((P1)),       _x20 = f4_b2f8((P2));       \
        const minifloat _x01 = f4_b2f8((P0) >> 8),  _x11 = f4_b2f8((P1) >> 8),  _x21 = f4_b2f8((P2) >> 8);  \
        const minifloat _x02 = f4_b2f8((P0) >> 16), _x12 = f4_b2f8((P1) >> 16), _x22 = f4_b2f8((P2) >> 16); \
        const minifloat _x03 = f4_b2f8((P0) >> 24), _x13 = f4_b2f8((P1) >> 24), _x23 = f4_b2f8((P2) >> 24); \
        b0 = v_f8_mac_acc32_b(v0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(v0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(v0, _x20, b2, 0); if (DO_W) v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(v1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(v1, _x21, b2, 0); if (DO_W) v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(v2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(v2, _x22, b2, 0); if (DO_W) v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(v3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(v3, _x23, b2, 0); if (DO_W) v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define F4_W2_M4_P2(P0, P1, P2, P3, DO_W) do {                                                     \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = f4_b2f8((P0)),       _x10 = f4_b2f8((P1)),       _x20 = f4_b2f8((P2)),       _x30 = f4_b2f8((P3));       \
        const minifloat _x01 = f4_b2f8((P0) >> 8),  _x11 = f4_b2f8((P1) >> 8),  _x21 = f4_b2f8((P2) >> 8),  _x31 = f4_b2f8((P3) >> 8);  \
        const minifloat _x02 = f4_b2f8((P0) >> 16), _x12 = f4_b2f8((P1) >> 16), _x22 = f4_b2f8((P2) >> 16), _x32 = f4_b2f8((P3) >> 16); \
        const minifloat _x03 = f4_b2f8((P0) >> 24), _x13 = f4_b2f8((P1) >> 24), _x23 = f4_b2f8((P2) >> 24), _x33 = f4_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b(v0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(v0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(v0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(v0, _x30, b3, 0); if (DO_W) v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(v1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(v1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(v1, _x31, b3, 0); if (DO_W) v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(v2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(v2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(v2, _x32, b3, 0); if (DO_W) v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(v3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(v3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(v3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(v3, _x33, b3, 0); if (DO_W) v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define F4_ST_YS_TILE(B, S0, S1, NBASE, FB, JS, TS) do {                                           \
        int5 _oc = {(NBASE), (FB), (JS), (TS), 0};                                                 \
        v_f32_st_tnsr(_oc, ys_part, (B).v1 * (S0)); _oc[0] = (NBASE) + 64;                         \
        v_f32_st_tnsr(_oc, ys_part, (B).v3 * (S0)); _oc[0] = (NBASE) + 128;                        \
        v_f32_st_tnsr(_oc, ys_part, (B).v2 * (S1)); _oc[0] = (NBASE) + 192;                        \
        v_f32_st_tnsr(_oc, ys_part, (B).v4 * (S1));                                                \
    } while (0)

#define F4_SELF_FENCE_ISSUE() do {                                                                 \
        aso(SW_INC | SW_VPU, 1, 0);                                                                \
        v_i32_st_tnsr_partial_rmw(syc, self_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0); \
        ++self_ep;                                                                                 \
    } while (0)

#define F4_SELF_FENCE_WAIT() do {                                                                  \
        _Pragma("loop_unroll(1)")                                                                  \
        for (int _pl = 0; _pl < 100000; ++_pl) {                                                   \
            cache_invalidate(SW_D | SW_RST_D_PREF);                                                \
            if (s_i32_ld_g(syp) - self_ep >= 0) break;                                             \
        }                                                                                          \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor u_m4, tensor u_exp, tensor u_tok,
          tensor w13_q, tensor w13_s, tensor w2_q, tensor w2_s,
          tensor act_priv, tensor sc_priv, tensor self_sync, tensor ys_part)
{
    const int tid   = get_index_space_offset()[0];
    const int KB13  = get_dim_size(w13_q, 1) >> 7;  // 16
    const int MAX_Q = get_dim_size(u_m4, 0) - 1;    // 32

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 syc = {0, tid, 0, 0, 0};
    __global__ int* syp = (__global__ int*)gen_addr(syc, self_sync);
    int self_ep = s_i32_ld_g(syp);

    int5 nc = {MAX_Q, tid, 0, 0, 0};
    const int NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m4));

    #pragma loop_unroll(1)
    for (int qi = 0; qi < NT; ++qi) {
        int5 qc = {qi, tid, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m4));
        const int cnt  = (code & 3) + 1;
        const int k0   = (code >> 2) & 15;
        const int u    = (code >> 6) & 127;
        const int fb   = (code >> 13) & 3;

        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        const int n13   = fb << 8;
        const int kbase = fb << 7;
        const unsigned int m_g = ((unsigned int)((fb << 1) + 0) | 0x80u) * 0x01010101u;
        const unsigned int m_u = ((unsigned int)((fb << 1) + 1) | 0x80u) * 0x01010101u;

        if (cnt == 1) {
            int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
            const float64 ws_lo = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
            const float64 ws_hi = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8;
            int5 scc0 = {0, ts0, 0, 0, 0};
            f4_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            f4_prefetch_x(x_f8, ts0);

            // Stage 1: w13 quarter fb (16-deep K pipeline = 4 KiB in flight!)
            int5 c0 = {n13, 0, e, 0, 0}, c1 = {n13, 1, e, 0, 0}, c2 = {n13, 2, e, 0, 0}, c3 = {n13, 3, e, 0, 0};
            minifloat256 w0  = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1  = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w2  = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3  = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            c0[1] = 4;  c1[1] = 5;  c2[1] = 6;  c3[1] = 7;
            minifloat256 w4  = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w5  = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w6  = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w7  = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            c0[1] = 8;  c1[1] = 9;  c2[1] = 10; c3[1] = 11;
            minifloat256 w8  = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w9  = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w10 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w11 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            c0[1] = 12; c1[1] = 13; c2[1] = 14; c3[1] = 15;
            minifloat256 w12 = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w13 = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w14 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w15 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            {
                const float64 z = (float64)0.0f;
                f4_vlm[0] = z; f4_vlm[1] = z; f4_vlm[2] = z; f4_vlm[3] = z;
            }
            int5 xc = {0, ts0, 0, 0, 0};
            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
            unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
            #pragma loop_unroll(1)
            for (int kb = 0; kb < KB13; ++kb) {
                const int last_kb = (kb == KB13 - 1);
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 7; ++s) {
                    F4_W13_M1_S4(w0,  w1,  w2,  w3,  p0, 1); p0 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w4,  w5,  w6,  w7,  p1, 1); p1 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w8,  w9,  w10, w11, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w12, w13, w14, w15, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                }
                if (!last_kb) {
                    F4_W13_M1_S4(w0,  w1,  w2,  w3,  p0, 1); p0 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w4,  w5,  w6,  w7,  p1, 1); p1 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w8,  w9,  w10, w11, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                    F4_W13_M1_S4(w12, w13, w14, w15, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                } else {
                    F4_W13_M1_S4(w0,  w1,  w2,  w3,  p0, 0);
                    F4_W13_M1_S4(w4,  w5,  w6,  w7,  p1, 0);
                    F4_W13_M1_S4(w8,  w9,  w10, w11, p2, 0);
                    F4_W13_M1_S4(w12, w13, w14, w15, p3, 0);
                }
                if (kb == 0) { f4_wraw[0] = ws_lo; f4_wraw[1] = ws_hi; }
                const float64 r_dg = f4_bcast_dg((kb == 0) ? ws_lo : f4_wraw[kb >> 3], (kb & 7) >> 1);
                const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
                const float64 sg = f4_shuf16(r_dg, m_g | hi), su = f4_shuf16(r_dg, m_u | hi);
                float64 t0 = f4_vlm[0], t1 = f4_vlm[1], t2 = f4_vlm[2], t3 = f4_vlm[3];
                f4_vlm[0] = v_f32_mac_b(b0.v1 + b1.v1, sg, t0);
                f4_vlm[1] = v_f32_mac_b(b0.v2 + b1.v2, su, t1);
                f4_vlm[2] = v_f32_mac_b(b0.v3 + b1.v3, sg, t2);
                f4_vlm[3] = v_f32_mac_b(b0.v4 + b1.v4, su, t3);
            }
            f4_swiglu_quant_1(0, tid, act_priv, sc_priv);
            F4_SELF_FENCE_ISSUE();

            // Pre-issue w2_s + first 16 w2_q HBM loads to hide 100% of self-fence latency!
            int5 w2sc = {0, e, 0, 0, 0};
            f4_w2s = v_f32_ld_tnsr_b(w2sc, w2_s, SW_L0CS);
            int5 d0 = {0, kbase, e, 0, 0}, d1 = {256, kbase, e, 0, 0}, d2 = {512, kbase, e, 0, 0}, d3 = {768, kbase, e, 0, 0};
            minifloat256 q0a = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS), q1a = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
            minifloat256 q2a = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS), q3a = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
            d0[1] = kbase + 1; d1[1] = kbase + 1; d2[1] = kbase + 1; d3[1] = kbase + 1;
            minifloat256 q0b = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS), q1b = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
            minifloat256 q2b = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS), q3b = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
            d0[1] = kbase + 2; d1[1] = kbase + 2; d2[1] = kbase + 2; d3[1] = kbase + 2;
            minifloat256 q0c = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS), q1c = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
            minifloat256 q2c = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS), q3c = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
            d0[1] = kbase + 3; d1[1] = kbase + 3; d2[1] = kbase + 3; d3[1] = kbase + 3;
            minifloat256 q0d = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS), q1d = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
            minifloat256 q2d = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS), q3d = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);

            F4_SELF_FENCE_WAIT();
            int5 sc0c = {0, 0, tid, 0, 0};
            const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc0c, sc_priv));
            const float64 r_dg = f4_bcast_dg(f4_w2s, fb);

            // Stage 2: w2 quarter fb -> 2 passes of M1_Q4 (1024 cols/pass = full 2048 cols, ZERO VLM!)
            #pragma loop_unroll(1)
            for (int pass = 0; pass < 2; ++pass) {
                const int n0 = pass << 10;
                const int gb = pass << 3;
                if (pass == 1) {
                    d0[0] = 1024; d1[0] = 1280; d2[0] = 1536; d3[0] = 1792;
                    d0[1] = kbase; d1[1] = kbase; d2[1] = kbase; d3[1] = kbase;
                    q0a = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS); q1a = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
                    q2a = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS); q3a = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
                    d0[1] = kbase + 1; d1[1] = kbase + 1; d2[1] = kbase + 1; d3[1] = kbase + 1;
                    q0b = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS); q1b = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
                    q2b = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS); q3b = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
                    d0[1] = kbase + 2; d1[1] = kbase + 2; d2[1] = kbase + 2; d3[1] = kbase + 2;
                    q0c = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS); q1c = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
                    q2c = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS); q3c = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
                    d0[1] = kbase + 3; d1[1] = kbase + 3; d2[1] = kbase + 3; d3[1] = kbase + 3;
                    q0d = v_f8_ld_tnsr_b(d0, w2_q, SW_L0CS); q1d = v_f8_ld_tnsr_b(d1, w2_q, SW_L0CS);
                    q2d = v_f8_ld_tnsr_b(d2, w2_q, SW_L0CS); q3d = v_f8_ld_tnsr_b(d3, w2_q, SW_L0CS);
                }
                int5 ac0 = {0, 0, tid, 0, 0};
                __global__ unsigned int* ap = (__global__ unsigned int*)gen_addr(ac0, act_priv);
                unsigned int a0 = s_u32_ld_g_inc(&ap), a1 = s_u32_ld_g_inc(&ap);
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 15; ++s) {
                    F4_W2_M1_Q4(q0a, q1a, q2a, q3a, a0,       1);
                    F4_W2_M1_Q4(q0b, q1b, q2b, q3b, a0 >> 8,  1);
                    F4_W2_M1_Q4(q0c, q1c, q2c, q3c, a0 >> 16, 1);
                    F4_W2_M1_Q4(q0d, q1d, q2d, q3d, a0 >> 24, 1); a0 = s_u32_ld_g_inc(&ap);
                    F4_W2_M1_Q4(q0a, q1a, q2a, q3a, a1,       1);
                    F4_W2_M1_Q4(q0b, q1b, q2b, q3b, a1 >> 8,  1);
                    F4_W2_M1_Q4(q0c, q1c, q2c, q3c, a1 >> 16, 1);
                    F4_W2_M1_Q4(q0d, q1d, q2d, q3d, a1 >> 24, 1); a1 = s_u32_ld_g_inc(&ap);
                }
                F4_W2_M1_Q4(q0a, q1a, q2a, q3a, a0,       1);
                F4_W2_M1_Q4(q0b, q1b, q2b, q3b, a0 >> 8,  1);
                F4_W2_M1_Q4(q0c, q1c, q2c, q3c, a0 >> 16, 1);
                F4_W2_M1_Q4(q0d, q1d, q2d, q3d, a0 >> 24, 1);
                F4_W2_M1_Q4(q0a, q1a, q2a, q3a, a1,       0);
                F4_W2_M1_Q4(q0b, q1b, q2b, q3b, a1 >> 8,  0);
                F4_W2_M1_Q4(q0c, q1c, q2c, q3c, a1 >> 16, 0);
                F4_W2_M1_Q4(q0d, q1d, q2d, q3d, a1 >> 24, 0);

                F4_ST_YS_TILE(b0, f4_shuf16(r_dg, f4_mk_mask(gb + 0)) * as0, f4_shuf16(r_dg, f4_mk_mask(gb + 1)) * as0, n0 +   0, fb, js0, ts0);
                F4_ST_YS_TILE(b1, f4_shuf16(r_dg, f4_mk_mask(gb + 2)) * as0, f4_shuf16(r_dg, f4_mk_mask(gb + 3)) * as0, n0 + 256, fb, js0, ts0);
                F4_ST_YS_TILE(b2, f4_shuf16(r_dg, f4_mk_mask(gb + 4)) * as0, f4_shuf16(r_dg, f4_mk_mask(gb + 5)) * as0, n0 + 512, fb, js0, ts0);
                F4_ST_YS_TILE(b3, f4_shuf16(r_dg, f4_mk_mask(gb + 6)) * as0, f4_shuf16(r_dg, f4_mk_mask(gb + 7)) * as0, n0 + 768, fb, js0, ts0);
            }
        } else if (cnt == 2) {
            int5 sf0 = {0, e, 0, 0, 0}, sf1 = {64, e, 0, 0, 0};
            const float64 ws_lo = v_f32_ld_tnsr_b(sf0, w13_s, SW_L0CS);
            const float64 ws_hi = v_f32_ld_tnsr_b(sf1, w13_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0};
            f4_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            f4_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            f4_prefetch_x(x_f8, ts0);
            f4_prefetch_x(x_f8, ts1);

            int5 c0 = {n13, 0, e, 0, 0}, c1 = {n13, 1, e, 0, 0}, c2 = {n13, 2, e, 0, 0}, c3 = {n13, 3, e, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            c0[1] = 4; c1[1] = 5; c2[1] = 6; c3[1] = 7;
            minifloat256 w4 = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w6 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            {
                const float64 z = (float64)0.0f;
                #pragma loop_unroll(8)
                for (int i = 0; i < 8; ++i) f4_vlm[i] = z;
            }
            int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, x_f8);
            __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, x_f8);
            unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
            unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
            #pragma loop_unroll(1)
            for (int kb = 0; kb < KB13; ++kb) {
                const int last_kb = (kb == KB13 - 1);
                float256 b0 = {0}, b1 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 15; ++s) {
                    F4_W13_M2_S4(w0, w1, w2, w3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                    F4_W13_M2_S4(w4, w5, w6, w7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                }
                if (!last_kb) {
                    F4_W13_M2_S4(w0, w1, w2, w3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                    F4_W13_M2_S4(w4, w5, w6, w7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                } else {
                    F4_W13_M2_S4(w0, w1, w2, w3, pa0, pb0, 0);
                    F4_W13_M2_S4(w4, w5, w6, w7, pa1, pb1, 0);
                }
                if (kb == 0) { f4_wraw[0] = ws_lo; f4_wraw[1] = ws_hi; }
                const float64 r_dg = f4_bcast_dg((kb == 0) ? ws_lo : f4_wraw[kb >> 3], (kb & 7) >> 1);
                const unsigned int hi = (kb & 1) ? 0x20202020u : 0u;
                const float64 sg = f4_shuf16(r_dg, m_g | hi), su = f4_shuf16(r_dg, m_u | hi);
                F4_VLM_MAC4(0, b0, sg, su);
                F4_VLM_MAC4(4, b1, sg, su);
            }
            f4_swiglu_quant_1(0, tid, act_priv, sc_priv);
            f4_swiglu_quant_1(1, tid, act_priv, sc_priv);
            F4_SELF_FENCE_ISSUE();

            int5 w2sc = {0, e, 0, 0, 0};
            f4_w2s = v_f32_ld_tnsr_b(w2sc, w2_s, SW_L0CS);
            int5 wc0 = {0, kbase, e, 0, 0}, wc1 = {0, kbase + 1, e, 0, 0}, wc2 = {0, kbase + 2, e, 0, 0}, wc3 = {0, kbase + 3, e, 0, 0};
            int5 uc0 = {256, kbase, e, 0, 0}, uc1 = {256, kbase + 1, e, 0, 0}, uc2 = {256, kbase + 2, e, 0, 0}, uc3 = {256, kbase + 3, e, 0, 0};
            minifloat256 q0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
            minifloat256 q1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
            minifloat256 q2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
            minifloat256 q3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
            wc0[1] = kbase + 4; wc1[1] = kbase + 5; wc2[1] = kbase + 6; wc3[1] = kbase + 7;
            uc0[1] = kbase + 4; uc1[1] = kbase + 5; uc2[1] = kbase + 6; uc3[1] = kbase + 7;
            minifloat256 q4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
            minifloat256 q5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
            minifloat256 q6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
            minifloat256 q7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
            F4_SELF_FENCE_WAIT();
            int5 sc0c = {0, 0, tid, 0, 0}, sc1c = {0, 1, tid, 0, 0};
            const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc0c, sc_priv));
            const float64 as1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc1c, sc_priv));
            const float64 r_dg = f4_bcast_dg(f4_w2s, fb);

            #pragma loop_unroll(1)
            for (int g = 0; g < 8; g += 2) {
                const int n0 = g << 8, n1 = (g + 1) << 8;
                if (g > 0) {
                    wc0[0] = n0; wc1[0] = n0; wc2[0] = n0; wc3[0] = n0;
                    uc0[0] = n1; uc1[0] = n1; uc2[0] = n1; uc3[0] = n1;
                    wc0[1] = kbase; wc1[1] = kbase + 1; wc2[1] = kbase + 2; wc3[1] = kbase + 3;
                    uc0[1] = kbase; uc1[1] = kbase + 1; uc2[1] = kbase + 2; uc3[1] = kbase + 3;
                    q0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                    q1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                    q2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                    q3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    wc0[1] = kbase + 4; wc1[1] = kbase + 5; wc2[1] = kbase + 6; wc3[1] = kbase + 7;
                    uc0[1] = kbase + 4; uc1[1] = kbase + 5; uc2[1] = kbase + 6; uc3[1] = kbase + 7;
                    q4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                    q5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                    q6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                    q7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                }
                int5 ac0 = {0, 0, tid, 0, 0}, ac1 = {0, 1, tid, 0, 0};
                __global__ unsigned int* ap0 = (__global__ unsigned int*)gen_addr(ac0, act_priv);
                __global__ unsigned int* ap1 = (__global__ unsigned int*)gen_addr(ac1, act_priv);
                unsigned int a0_p = s_u32_ld_g_inc(&ap0), b0_p = s_u32_ld_g_inc(&ap1);
                unsigned int a1_p = s_u32_ld_g_inc(&ap0), b1_p = s_u32_ld_g_inc(&ap1);
                float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 15; ++s) {
                    F4_W2_M2_P4(q0, q1, q2, q3, u0, u1, u2, u3, a0_p, b0_p, 1);
                    a0_p = s_u32_ld_g_inc(&ap0); b0_p = s_u32_ld_g_inc(&ap1);
                    F4_W2_M2_P4(q4, q5, q6, q7, u4, u5, u6, u7, a1_p, b1_p, 1);
                    a1_p = s_u32_ld_g_inc(&ap0); b1_p = s_u32_ld_g_inc(&ap1);
                }
                F4_W2_M2_P4(q0, q1, q2, q3, u0, u1, u2, u3, a0_p, b0_p, 0);
                F4_W2_M2_P4(q4, q5, q6, q7, u4, u5, u6, u7, a1_p, b1_p, 0);

                const float64 ws0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 0)), ws1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 1));
                const float64 wd0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 2)), wd1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 3));
                F4_ST_YS_TILE(b0, ws0 * as0, ws1 * as0, n0, fb, js0, ts0);
                F4_ST_YS_TILE(b1, ws0 * as1, ws1 * as1, n0, fb, js1, ts1);
                F4_ST_YS_TILE(c0, wd0 * as0, wd1 * as0, n1, fb, js0, ts0);
                F4_ST_YS_TILE(c1, wd0 * as1, wd1 * as1, n1, fb, js1, ts1);
            }
        } else {
            // cnt == 3 or 4: direct L0D x_f8 (stays hot in 32 KiB L0D!) + 8-deep w13 + 8-weight w2 (ZERO VLM!)
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            int5 tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
            const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            const int ts2 = pk2 & 255, js2 = pk2 >> 8, ts3 = pk3 & 255, js3 = pk3 >> 8;
            int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0}, scc2 = {0, ts2, 0, 0, 0}, scc3 = {0, ts3, 0, 0, 0};
            f4_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            f4_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            f4_exs[2] = s_f32_ld_g((__global__ float*)gen_addr(scc2, x_sc));
            if (cnt == 4) f4_exs[3] = s_f32_ld_g((__global__ float*)gen_addr(scc3, x_sc));
            f4_prefetch_x(x_f8, ts0); f4_prefetch_x(x_f8, ts1); f4_prefetch_x(x_f8, ts2);
            if (cnt == 4) f4_prefetch_x(x_f8, ts3);

            int5 c0 = {n13, 0, e, 0, 0}, c1 = {n13, 1, e, 0, 0}, c2 = {n13, 2, e, 0, 0}, c3 = {n13, 3, e, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            c0[1] = 4; c1[1] = 5; c2[1] = 6; c3[1] = 7;
            minifloat256 w4 = v_f8_ld_tnsr_b(c0, w13_q, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w13_q, SW_L0CS);
            minifloat256 w6 = v_f8_ld_tnsr_b(c2, w13_q, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w13_q, SW_L0CS);
            {
                const float64 z = (float64)0.0f;
                #pragma loop_unroll(8)
                for (int i = 0; i < 16; ++i) f4_vlm[i] = z;
            }
            if (cnt == 3) {
                int5 x0c = {0, ts0, 0, 0, 0}, x1c = {0, ts1, 0, 0, 0}, x2c = {0, ts2, 0, 0, 0};
                __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr(x0c, x_f8);
                __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr(x1c, x_f8);
                __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr(x2c, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2);
                unsigned int q0 = s_u32_ld_g_inc(&gx0), q1 = s_u32_ld_g_inc(&gx1), q2 = s_u32_ld_g_inc(&gx2);
                #pragma loop_unroll(1)
                for (int kb = 0; kb < KB13; ++kb) {
                    const int last_kb = (kb == KB13 - 1);
                    int5 sc = {(kb << 3) + (fb << 1), e, 0, 0, 0};
                    __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                    const float sg = s_f32_ld_g_inc(&sp), su = s_f32_ld_g_inc(&sp);
                    float256 b0 = {0}, b1 = {0}, b2 = {0};
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        F4_W13_M3_S4(w0, w1, w2, w3, p0, p1, p2, 1); p0 = s_u32_ld_g_inc(&gx0); p1 = s_u32_ld_g_inc(&gx1); p2 = s_u32_ld_g_inc(&gx2);
                        F4_W13_M3_S4(w4, w5, w6, w7, q0, q1, q2, 1); q0 = s_u32_ld_g_inc(&gx0); q1 = s_u32_ld_g_inc(&gx1); q2 = s_u32_ld_g_inc(&gx2);
                    }
                    if (!last_kb) {
                        F4_W13_M3_S4(w0, w1, w2, w3, p0, p1, p2, 1); p0 = s_u32_ld_g_inc(&gx0); p1 = s_u32_ld_g_inc(&gx1); p2 = s_u32_ld_g_inc(&gx2);
                        F4_W13_M3_S4(w4, w5, w6, w7, q0, q1, q2, 1); q0 = s_u32_ld_g_inc(&gx0); q1 = s_u32_ld_g_inc(&gx1); q2 = s_u32_ld_g_inc(&gx2);
                    } else {
                        F4_W13_M3_S4(w0, w1, w2, w3, p0, p1, p2, 0);
                        F4_W13_M3_S4(w4, w5, w6, w7, q0, q1, q2, 0);
                    }
                    F4_VLM_MAC4(0, b0, sg, su); F4_VLM_MAC4(4, b1, sg, su); F4_VLM_MAC4(8, b2, sg, su);
                }
                f4_swiglu_quant_1(0, tid, act_priv, sc_priv);
                f4_swiglu_quant_1(1, tid, act_priv, sc_priv);
                f4_swiglu_quant_1(2, tid, act_priv, sc_priv);
                F4_SELF_FENCE_ISSUE();

                int5 w2sc = {0, e, 0, 0, 0};
                f4_w2s = v_f32_ld_tnsr_b(w2sc, w2_s, SW_L0CS);
                int5 wc0 = {0, kbase, e, 0, 0}, wc1 = {0, kbase + 1, e, 0, 0}, wc2 = {0, kbase + 2, e, 0, 0}, wc3 = {0, kbase + 3, e, 0, 0};
                int5 uc0 = {256, kbase, e, 0, 0}, uc1 = {256, kbase + 1, e, 0, 0}, uc2 = {256, kbase + 2, e, 0, 0}, uc3 = {256, kbase + 3, e, 0, 0};
                minifloat256 v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                F4_SELF_FENCE_WAIT();
                int5 sc0c = {0, 0, tid, 0, 0}, sc1c = {0, 1, tid, 0, 0}, sc2c = {0, 2, tid, 0, 0};
                const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc0c, sc_priv));
                const float64 as1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc1c, sc_priv));
                const float64 as2 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc2c, sc_priv));
                const float64 r_dg = f4_bcast_dg(f4_w2s, fb);

                #pragma loop_unroll(1)
                for (int g = 0; g < 8; g += 2) {
                    const int n0 = g << 8, n1 = (g + 1) << 8;
                    if (g > 0) {
                        wc0[0] = n0; wc1[0] = n0; wc2[0] = n0; wc3[0] = n0;
                        uc0[0] = n1; uc1[0] = n1; uc2[0] = n1; uc3[0] = n1;
                        wc0[1] = kbase; wc1[1] = kbase + 1; wc2[1] = kbase + 2; wc3[1] = kbase + 3;
                        uc0[1] = kbase; uc1[1] = kbase + 1; uc2[1] = kbase + 2; uc3[1] = kbase + 3;
                        v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                        v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                        v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                        v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    }
                    int5 a0c = {0, 0, tid, 0, 0}, a1c = {0, 1, tid, 0, 0}, a2c = {0, 2, tid, 0, 0};
                    __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(a0c, act_priv);
                    __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(a1c, act_priv);
                    __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(a2c, act_priv);
                    unsigned int ap0 = s_u32_ld_g_inc(&p0p), ap1 = s_u32_ld_g_inc(&p1p), ap2 = s_u32_ld_g_inc(&p2p);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, c0 = {0}, c1 = {0}, c2 = {0};
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        F4_W2_M3_P2(ap0, ap1, ap2, 1);
                        ap0 = s_u32_ld_g_inc(&p0p); ap1 = s_u32_ld_g_inc(&p1p); ap2 = s_u32_ld_g_inc(&p2p);
                    }
                    F4_W2_M3_P2(ap0, ap1, ap2, 0);
                    const float64 ws0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 0)), ws1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 1));
                    const float64 wd0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 2)), wd1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 3));
                    F4_ST_YS_TILE(b0, ws0 * as0, ws1 * as0, n0, fb, js0, ts0);
                    F4_ST_YS_TILE(b1, ws0 * as1, ws1 * as1, n0, fb, js1, ts1);
                    F4_ST_YS_TILE(b2, ws0 * as2, ws1 * as2, n0, fb, js2, ts2);
                    F4_ST_YS_TILE(c0, wd0 * as0, wd1 * as0, n1, fb, js0, ts0);
                    F4_ST_YS_TILE(c1, wd0 * as1, wd1 * as1, n1, fb, js1, ts1);
                    F4_ST_YS_TILE(c2, wd0 * as2, wd1 * as2, n1, fb, js2, ts2);
                }
            } else {
                int5 x0c = {0, ts0, 0, 0, 0}, x1c = {0, ts1, 0, 0, 0}, x2c = {0, ts2, 0, 0, 0}, x3c = {0, ts3, 0, 0, 0};
                __global__ unsigned int* gx0 = (__global__ unsigned int*)gen_addr(x0c, x_f8);
                __global__ unsigned int* gx1 = (__global__ unsigned int*)gen_addr(x1c, x_f8);
                __global__ unsigned int* gx2 = (__global__ unsigned int*)gen_addr(x2c, x_f8);
                __global__ unsigned int* gx3 = (__global__ unsigned int*)gen_addr(x3c, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&gx0), p1 = s_u32_ld_g_inc(&gx1), p2 = s_u32_ld_g_inc(&gx2), p3 = s_u32_ld_g_inc(&gx3);
                unsigned int q0 = s_u32_ld_g_inc(&gx0), q1 = s_u32_ld_g_inc(&gx1), q2 = s_u32_ld_g_inc(&gx2), q3 = s_u32_ld_g_inc(&gx3);
                #pragma loop_unroll(1)
                for (int kb = 0; kb < KB13; ++kb) {
                    const int last_kb = (kb == KB13 - 1);
                    int5 sc = {(kb << 3) + (fb << 1), e, 0, 0, 0};
                    __global__ float* sp = (__global__ float*)gen_addr(sc, w13_s);
                    const float sg = s_f32_ld_g_inc(&sp), su = s_f32_ld_g_inc(&sp);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        F4_W13_M4_S4(w0, w1, w2, w3, p0, p1, p2, p3, 1);
                        p0 = s_u32_ld_g_inc(&gx0); p1 = s_u32_ld_g_inc(&gx1); p2 = s_u32_ld_g_inc(&gx2); p3 = s_u32_ld_g_inc(&gx3);
                        F4_W13_M4_S4(w4, w5, w6, w7, q0, q1, q2, q3, 1);
                        q0 = s_u32_ld_g_inc(&gx0); q1 = s_u32_ld_g_inc(&gx1); q2 = s_u32_ld_g_inc(&gx2); q3 = s_u32_ld_g_inc(&gx3);
                    }
                    if (!last_kb) {
                        F4_W13_M4_S4(w0, w1, w2, w3, p0, p1, p2, p3, 1);
                        p0 = s_u32_ld_g_inc(&gx0); p1 = s_u32_ld_g_inc(&gx1); p2 = s_u32_ld_g_inc(&gx2); p3 = s_u32_ld_g_inc(&gx3);
                        F4_W13_M4_S4(w4, w5, w6, w7, q0, q1, q2, q3, 1);
                        q0 = s_u32_ld_g_inc(&gx0); q1 = s_u32_ld_g_inc(&gx1); q2 = s_u32_ld_g_inc(&gx2); q3 = s_u32_ld_g_inc(&gx3);
                    } else {
                        F4_W13_M4_S4(w0, w1, w2, w3, p0, p1, p2, p3, 0);
                        F4_W13_M4_S4(w4, w5, w6, w7, q0, q1, q2, q3, 0);
                    }
                    F4_VLM_MAC4(0, b0, sg, su); F4_VLM_MAC4(4, b1, sg, su);
                    F4_VLM_MAC4(8, b2, sg, su); F4_VLM_MAC4(12, b3, sg, su);
                }
                f4_swiglu_quant_1(0, tid, act_priv, sc_priv);
                f4_swiglu_quant_1(1, tid, act_priv, sc_priv);
                f4_swiglu_quant_1(2, tid, act_priv, sc_priv);
                f4_swiglu_quant_1(3, tid, act_priv, sc_priv);
                F4_SELF_FENCE_ISSUE();

                int5 w2sc = {0, e, 0, 0, 0};
                f4_w2s = v_f32_ld_tnsr_b(w2sc, w2_s, SW_L0CS);
                int5 wc0 = {0, kbase, e, 0, 0}, wc1 = {0, kbase + 1, e, 0, 0}, wc2 = {0, kbase + 2, e, 0, 0}, wc3 = {0, kbase + 3, e, 0, 0};
                int5 uc0 = {256, kbase, e, 0, 0}, uc1 = {256, kbase + 1, e, 0, 0}, uc2 = {256, kbase + 2, e, 0, 0}, uc3 = {256, kbase + 3, e, 0, 0};
                minifloat256 v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                F4_SELF_FENCE_WAIT();
                int5 sc0c = {0, 0, tid, 0, 0}, sc1c = {0, 1, tid, 0, 0}, sc2c = {0, 2, tid, 0, 0}, sc3c = {0, 3, tid, 0, 0};
                const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc0c, sc_priv));
                const float64 as1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc1c, sc_priv));
                const float64 as2 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc2c, sc_priv));
                const float64 as3 = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc3c, sc_priv));
                const float64 r_dg = f4_bcast_dg(f4_w2s, fb);

                #pragma loop_unroll(1)
                for (int g = 0; g < 8; g += 2) {
                    const int n0 = g << 8, n1 = (g + 1) << 8;
                    if (g > 0) {
                        wc0[0] = n0; wc1[0] = n0; wc2[0] = n0; wc3[0] = n0;
                        uc0[0] = n1; uc1[0] = n1; uc2[0] = n1; uc3[0] = n1;
                        wc0[1] = kbase; wc1[1] = kbase + 1; wc2[1] = kbase + 2; wc3[1] = kbase + 3;
                        uc0[1] = kbase; uc1[1] = kbase + 1; uc2[1] = kbase + 2; uc3[1] = kbase + 3;
                        v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                        v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                        v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                        v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    }
                    int5 a0c = {0, 0, tid, 0, 0}, a1c = {0, 1, tid, 0, 0}, a2c = {0, 2, tid, 0, 0}, a3c = {0, 3, tid, 0, 0};
                    __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(a0c, act_priv);
                    __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(a1c, act_priv);
                    __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(a2c, act_priv);
                    __global__ unsigned int* p3p = (__global__ unsigned int*)gen_addr(a3c, act_priv);
                    unsigned int ap0 = s_u32_ld_g_inc(&p0p), ap1 = s_u32_ld_g_inc(&p1p), ap2 = s_u32_ld_g_inc(&p2p), ap3 = s_u32_ld_g_inc(&p3p);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0}, c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        F4_W2_M4_P2(ap0, ap1, ap2, ap3, 1);
                        ap0 = s_u32_ld_g_inc(&p0p); ap1 = s_u32_ld_g_inc(&p1p); ap2 = s_u32_ld_g_inc(&p2p); ap3 = s_u32_ld_g_inc(&p3p);
                    }
                    F4_W2_M4_P2(ap0, ap1, ap2, ap3, 0);
                    const float64 ws0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 0)), ws1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 1));
                    const float64 wd0 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 2)), wd1 = f4_shuf16(r_dg, f4_mk_mask((g << 1) + 3));
                    F4_ST_YS_TILE(b0, ws0 * as0, ws1 * as0, n0, fb, js0, ts0);
                    F4_ST_YS_TILE(b1, ws0 * as1, ws1 * as1, n0, fb, js1, ts1);
                    F4_ST_YS_TILE(b2, ws0 * as2, ws1 * as2, n0, fb, js2, ts2);
                    F4_ST_YS_TILE(b3, ws0 * as3, ws1 * as3, n0, fb, js3, ts3);
                    F4_ST_YS_TILE(c0, wd0 * as0, wd1 * as0, n1, fb, js0, ts0);
                    F4_ST_YS_TILE(c1, wd0 * as1, wd1 * as1, n1, fb, js1, ts1);
                    F4_ST_YS_TILE(c2, wd0 * as2, wd1 * as2, n1, fb, js2, ts2);
                    F4_ST_YS_TILE(c3, wd0 * as3, wd1 * as3, n1, fb, js3, ts3);
                }
            }
        }
    }
}
