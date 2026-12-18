// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct V=4 Fused HC Stage 2+3+4: SiLU+Q8 + FP8 W_up_f8_T + LUT Mix + FP8 Q8 (LEAN L0I)!
// Replaces tpc:hc_silu_qtr_f8s_q8 + SOB + mme:v4_hc_up_f8 + SOB + tpc:hc_mix_q8_f8s (3 stages + 2 SOBs -> 1 kernel!).
// Runs on 16 TPCs (0..15, disjoint from q4m_hc_inj_mt on TPCs 20..23!).
// Lean L0I architecture (~20 KiB .text, ZERO inner-loop VRF spills!):
//   - 2-deep SWP on W_up_f8_T (wA0,wB0,wA1,wB1 = 4 VRFs + 32 acc VRFs = 36 VRFs -> 0 inner spills!)
//   - Single 2-step GEMM loop (k2=0..126) + single 1-copy Phase-3 mix loop (t=0..3) via volatile VLM!
// Tensors (dim 0 fastest):
//   0:  d0_raw     bf16 [256, 4]
//   1:  hn_sc      f32  [64, 4]          (may alias xq_sc; read before Barrier 1)
//   2:  w_dn_sint  f32  [256]
//   3:  hc_d1      f8   [256, 4]         (SRAM 1 KiB bridge)
//   4:  d1_sc      f32  [64, 4]          (SRAM 1 KiB non-aliasing scale bridge)
//   5:  w_up_f8_t  f8   [256, 2, 16, 256]
//   6:  w_up_s     bf16 [8192]
//   7:  hn_bf16    bf16 [8192, 4]
//   8:  mk_sync    i32  [64, 128]        (SRAM rows 24..39 flags, 48 B1(4 TPC), 49 B2(16 TPC), 50..65 pmax)
//   9:  x_in       bf16 [2048, 4]        (written when write_bf16 != 0)
//  10:  xq_f8      f8   [2048, 4]        (written after Barrier 2)
//  11:  xq_sc      f32  [64, 4]          (written by cg==0 after Barrier 2)
// Index space: [16] (16 co-resident TPCs, cg=0..15). Params: write_bf16 (i32).
#include "bf16_sig_lut_gaudi2.h"

#define Q4HCS_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float                 q4hcs_dsc[4];
volatile __local__ uchar256     q4hcs_sh[3];
volatile __local__ bfloat128    q4hcs_xb[4];
volatile __local__ float64      q4hcs_u[32];  // 8 KiB VLM: [t*8 + 0..7] = {a.v1,a.v3, a.v2,a.v4, b.v1,b.v3, b.v2,b.v4}

static inline minifloat q4hcs_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4hcs_bcast_dg0(float64 v) {
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, Q4HCS_ALL_DG, v);
}

static inline float64 q4hcs_shuf4(float64 dg0, int lane) {
    const unsigned int m = (unsigned int)((lane & 7) | 0x80) * 0x01010101u;
    const uint64 idx = (uint64)m;
    return v_f32_shuffle_b(dg0, *((uchar256*)&idx), 0, dg0);
}

static inline float64 q4hcs_max64(float64 x) {
    const uchar256 c4 = q4hcs_sh[0], c2 = q4hcs_sh[1], c1 = q4hcs_sh[2];
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCS_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCS_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 q4hcs_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 q4hcs_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

#define Q4HCS_STEP(WA, WB, X0, X1, X2, X3, DO_LD) do {                                             \
    a0 = v_f8_mac_acc32_b((WA), (X0), a0, 0);                                                      \
    a1 = v_f8_mac_acc32_b((WA), (X1), a1, 0);                                                      \
    a2 = v_f8_mac_acc32_b((WA), (X2), a2, 0);                                                      \
    a3 = v_f8_mac_acc32_b((WA), (X3), a3, 0);                                                      \
    if (DO_LD) { (WA) = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] += 1; }                    \
    b0 = v_f8_mac_acc32_b((WB), (X0), b0, 0);                                                      \
    b1 = v_f8_mac_acc32_b((WB), (X1), b1, 0);                                                      \
    b2 = v_f8_mac_acc32_b((WB), (X2), b2, 0);                                                      \
    b3 = v_f8_mac_acc32_b((WB), (X3), b3, 0);                                                      \
    if (DO_LD) { (WB) = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] += 1; }                    \
} while (0)

#define Q4HCS_ST_U(TIDX, AA, BB) do {                                                              \
    q4hcs_u[(TIDX) * 8 + 0] = (AA).v1; q4hcs_u[(TIDX) * 8 + 1] = (AA).v3;                          \
    q4hcs_u[(TIDX) * 8 + 2] = (AA).v2; q4hcs_u[(TIDX) * 8 + 3] = (AA).v4;                          \
    q4hcs_u[(TIDX) * 8 + 4] = (BB).v1; q4hcs_u[(TIDX) * 8 + 5] = (BB).v3;                          \
    q4hcs_u[(TIDX) * 8 + 6] = (BB).v2; q4hcs_u[(TIDX) * 8 + 7] = (BB).v4;                          \
} while (0)

void main(tensor d0_raw, tensor hn_sc, tensor w_dn_sint, tensor hc_d1, tensor d1_sc,
          tensor w_up_f8_t, tensor w_up_s, tensor hn_bf16, tensor mk_sync,
          tensor x_in, tensor xq_f8, tensor xq_sc, int write_bf16)
{
    const int cg = get_index_space_offset()[0];
    if (cg >= 16) return;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 fl_c = {0, 24 + cg, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);

    const uint64 lanes  = read_lane_id_4b_b();
    const int64  ilanes = (int64)lanes;
    const uint64 l8     = lanes & 7u;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4hcs_sh[0] = *((uchar256*)&c4u);
    q4hcs_sh[1] = *((uchar256*)&c2u);
    q4hcs_sh[2] = *((uchar256*)&c1u);

    // ---- Phase 1 (4 TPCs, cg=0..3): exact hc_silu_qtr_f8s_q8 -> SRAM hc_d1 [256,4] + d1_sc [64,4] ----
    int5 c1c = {0, 48, 0, 0, 0};
    if (cg < 4) {
        int5 wc0 = {0, 0, 0, 0, 0}, wc1 = {64, 0, 0, 0, 0}, wc2 = {128, 0, 0, 0, 0}, wc3 = {192, 0, 0, 0, 0};
        const float64 ws0a = v_f32_ld_tnsr_b(wc0, w_dn_sint, SW_L0CS);
        const float64 ws0b = v_f32_ld_tnsr_b(wc1, w_dn_sint, SW_L0CS);
        const float64 ws1a = v_f32_ld_tnsr_b(wc2, w_dn_sint, SW_L0CS);
        const float64 ws1b = v_f32_ld_tnsr_b(wc3, w_dn_sint, SW_L0CS);

        int5 sc_n = {0, cg, 0, 0, 0}, r0 = {0, cg, 0, 0, 0}, r1 = {128, cg, 0, 0, 0};
        const float64 hq = v_f32_ld_tnsr_b(sc_n, hn_sc, SW_L0CS) * 0.25f;
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(r0, d0_raw, SW_L0CS));
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(r1, d0_raw, SW_L0CS));
        const bfloat128 q0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * (ws0a * hq), f0.v2 * (ws0b * hq)});
        const bfloat128 q1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * (ws1a * hq), f1.v2 * (ws1b * hq)});

        bfloat128 tab0, tab1, s0, s1;
        bf16_sig_lut_init(&tab0, &tab1);
        BF16_SIG2_LUT(q0, q1, tab0, tab1, s0, s1);
        const bfloat128 o0 = q0 * s0, o1 = q1 * s1;

        const bfloat128 mxb = v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1));
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mxb);
        const float64 mx64 = q4hcs_max64(v_f32_max_b(mxf.v1, mxf.v2));
        const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        inv = inv * (2.0f - scv * inv);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv, inv});

        v_f32_st_tnsr(sc_n, d1_sc, scv);
        v_f8_st_tnsr(r0, hc_d1, q4hcs_pair256(o0 * inv_b, o1 * inv_b));
        aso(SW_INC | SW_VPU, 1, 0);
        v_i32_st_tnsr_partial_rmw(c1c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    }

    // Issue 2-deep HBM prefetch of W_up_f8_T BEFORE Barrier 1 poll (only 4 VRFs -> 0 spills!)
    int5 upA = {0, 0, cg, 0, 0}, upB = {0, 1, cg, 0, 0};
    minifloat256 wA0 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 1;
    minifloat256 wB0 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 1;
    minifloat256 wA1 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 2;
    minifloat256 wB1 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 2;

    const int tgt1 = epoch * 4;
    __global__ int* c1p = (__global__ int*)gen_addr(c1c, mk_sync);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(c1p) - tgt1 >= 0) break;
    }

    int5 dc0 = {0, 0, 0, 0, 0}, dc1 = {0, 1, 0, 0, 0}, dc2 = {0, 2, 0, 0, 0}, dc3 = {0, 3, 0, 0, 0};
    __global__ unsigned int* dp0 = (__global__ unsigned int*)gen_addr(dc0, hc_d1);
    __global__ unsigned int* dp1 = (__global__ unsigned int*)gen_addr(dc1, hc_d1);
    __global__ unsigned int* dp2 = (__global__ unsigned int*)gen_addr(dc2, hc_d1);
    __global__ unsigned int* dp3 = (__global__ unsigned int*)gen_addr(dc3, hc_d1);
    prefetch((__global__ void*)dp0); prefetch((__global__ void*)dp1);
    prefetch((__global__ void*)dp2); prefetch((__global__ void*)dp3);

    q4hcs_dsc[0] = s_f32_ld_g((__global__ float*)gen_addr(dc0, d1_sc));
    q4hcs_dsc[1] = s_f32_ld_g((__global__ float*)gen_addr(dc1, d1_sc));
    q4hcs_dsc[2] = s_f32_ld_g((__global__ float*)gen_addr(dc2, d1_sc));
    q4hcs_dsc[3] = s_f32_ld_g((__global__ float*)gen_addr(dc3, d1_sc));

    // ---- Phase 2 (16 TPCs): Lean 2-deep SWP FP8xFP8->FP32 GEMM W_up_f8_T x hc_d1 (0 spills!) ----
    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
    unsigned int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    #pragma loop_unroll(1)
    for (int k2 = 0; k2 < 127; ++k2) {
        if ((k2 & 1) == 0) {
            p0 = s_u32_ld_g_inc(&dp0); p1 = s_u32_ld_g_inc(&dp1);
            p2 = s_u32_ld_g_inc(&dp2); p3 = s_u32_ld_g_inc(&dp3);
        } else {
            p0 >>= 16; p1 >>= 16; p2 >>= 16; p3 >>= 16;
        }
        Q4HCS_STEP(wA0, wB0, q4hcs_b2f8(p0),      q4hcs_b2f8(p1),      q4hcs_b2f8(p2),      q4hcs_b2f8(p3),      1);
        Q4HCS_STEP(wA1, wB1, q4hcs_b2f8(p0 >> 8), q4hcs_b2f8(p1 >> 8), q4hcs_b2f8(p2 >> 8), q4hcs_b2f8(p3 >> 8), 1);
    }
    p0 >>= 16; p1 >>= 16; p2 >>= 16; p3 >>= 16;
    Q4HCS_STEP(wA0, wB0, q4hcs_b2f8(p0),      q4hcs_b2f8(p1),      q4hcs_b2f8(p2),      q4hcs_b2f8(p3),      0);
    Q4HCS_STEP(wA1, wB1, q4hcs_b2f8(p0 >> 8), q4hcs_b2f8(p1 >> 8), q4hcs_b2f8(p2 >> 8), q4hcs_b2f8(p3 >> 8), 0);

    Q4HCS_ST_U(0, a0, b0);
    Q4HCS_ST_U(1, a1, b1);
    Q4HCS_ST_U(2, a2, b2);
    Q4HCS_ST_U(3, a3, b3);

    // ---- Phase 3 (16 TPCs): Compact 1-copy BF16 Rescale + BF16_SIG4_LUT_QTR + 4-Stream Mix ----
    const int col = cg << 7;
    int5 wsc0 = {col, 0, 0, 0, 0}, wsc1 = {2048 + col, 0, 0, 0, 0};
    int5 wsc2 = {4096 + col, 0, 0, 0, 0}, wsc3 = {6144 + col, 0, 0, 0, 0};
    const bfloat128 wu0 = v_bf16_ld_tnsr_b(wsc0, w_up_s, SW_L0CS);
    const bfloat128 wu1 = v_bf16_ld_tnsr_b(wsc1, w_up_s, SW_L0CS);
    const bfloat128 wu2 = v_bf16_ld_tnsr_b(wsc2, w_up_s, SW_L0CS);
    const bfloat128 wu3 = v_bf16_ld_tnsr_b(wsc3, w_up_s, SW_L0CS);
    bfloat128 qtab0, qtab1;
    bf16_sig_lut_qtr_init(&qtab0, &qtab1);
    float64 pmax_v = 0.0f;

    #pragma loop_unroll(1)
    for (int t = 0; t < 4; ++t) {
        const int ub = t << 3;
        int5 h0c = {col, t, 0, 0, 0}, h1c = {2048 + col, t, 0, 0, 0};
        int5 h2c = {4096 + col, t, 0, 0, 0}, h3c = {6144 + col, t, 0, 0, 0};
        const bfloat128 h0 = v_bf16_ld_tnsr_b(h0c, hn_bf16, SW_L0CS);
        const bfloat128 h1 = v_bf16_ld_tnsr_b(h1c, hn_bf16, SW_L0CS);
        const bfloat128 h2 = v_bf16_ld_tnsr_b(h2c, hn_bf16, SW_L0CS);
        const bfloat128 h3 = v_bf16_ld_tnsr_b(h3c, hn_bf16, SW_L0CS);
        const float64 df = (float64)q4hcs_dsc[t];
        const bfloat128 db = v_convert_f32_to_bf16_all_b((float64_pair_t){df, df});
        const bfloat128 u0 = v_convert_f32_to_bf16_all_b((float64_pair_t){q4hcs_u[ub + 0], q4hcs_u[ub + 1]}) * (wu0 * db);
        const bfloat128 u1 = v_convert_f32_to_bf16_all_b((float64_pair_t){q4hcs_u[ub + 2], q4hcs_u[ub + 3]}) * (wu1 * db);
        const bfloat128 u2 = v_convert_f32_to_bf16_all_b((float64_pair_t){q4hcs_u[ub + 4], q4hcs_u[ub + 5]}) * (wu2 * db);
        const bfloat128 u3 = v_convert_f32_to_bf16_all_b((float64_pair_t){q4hcs_u[ub + 6], q4hcs_u[ub + 7]}) * (wu3 * db);
        bfloat128 sg0, sg1, sg2, sg3;
        BF16_SIG4_LUT_QTR(u0, u1, u2, u3, qtab0, qtab1, sg0, sg1, sg2, sg3);
        float128 pa0 = {0}, pa1 = {0};
        pa0 = v_bf16_mac_acc32_b(sg0, h0, pa0, 0);
        pa1 = v_bf16_mac_acc32_b(sg1, h1, pa1, 0);
        pa0 = v_bf16_mac_acc32_b(sg2, h2, pa0, 0);
        pa1 = v_bf16_mac_acc32_b(sg3, h3, pa1, 0);
        const bfloat128 xb = v_convert_f32_to_bf16_all_b((float64_pair_t){pa0.v1 + pa1.v1, pa0.v2 + pa1.v2});
        if (write_bf16) v_bf16_st_tnsr(h0c, x_in, xb);
        q4hcs_xb[t] = xb;
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(xb));
        const float64 lm = q4hcs_max64(v_f32_max_b(mxf.v1, mxf.v2));
        pmax_v = v_f32_sel_eq_i32_b(ilanes, t, lm, pmax_v);
    }

    // ---- Phase 4 (16 TPCs): RMW Barrier 2 (row 49) + 1-Vector Global Max + FP8 Quant ----
    int5 pm_c = {0, 50 + cg, 0, 0, 0};
    v_i32_st_tnsr(pm_c, mk_sync, as_int64(pmax_v));
    aso(SW_INC | SW_VPU, 1, 0);
    int5 c2c = {0, 49, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(c2c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    const int tgt2 = epoch * 16;
    __global__ int* c2p = (__global__ int*)gen_addr(c2c, mk_sync);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(c2p) - tgt2 >= 0) break;
    }

    int5 r0c = {0, 50, 0, 0, 0};
    float64 gmx = as_float64(v_i32_ld_tnsr_b(r0c, mk_sync, SW_L0CS));
    #pragma loop_unroll(4)
    for (int p = 1; p < 16; ++p) {
        int5 rpc = {0, 50 + p, 0, 0, 0};
        gmx = v_f32_max_b(gmx, as_float64(v_i32_ld_tnsr_b(rpc, mk_sync, SW_L0CS)));
    }

    const float64 sc_vec = (gmx + 1e-8f) * (1.0f / 240.0f);
    float64 inv_vec = as_float64((int64)0x7ef311c3 - as_int64(sc_vec));
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    const float64 sc_dg0  = q4hcs_bcast_dg0(sc_vec);
    const float64 inv_dg0 = q4hcs_bcast_dg0(inv_vec);

    #pragma loop_unroll(1)
    for (int t = 0; t < 4; ++t) {
        const float64 inv_t = q4hcs_shuf4(inv_dg0, t);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_t, inv_t});
        if (cg == 0) {
            const float64 sc_t = q4hcs_shuf4(sc_dg0, t);
            int5 scc_o = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc_o, xq_sc, sc_t);
        }
        int5 oc = {col, t, 0, 0, 0};
        v_f8_st_tnsr_partial(oc, xq_f8, q4hcs_lo128(q4hcs_xb[t] * inv_b), 127, 0);
    }
}
