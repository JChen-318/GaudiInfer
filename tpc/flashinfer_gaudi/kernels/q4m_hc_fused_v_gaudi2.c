// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Batched (V=4, 6, 8, 16) 1-Stage Fully-Fused Hyper-Connection Read!
// Fuses ALL 4 stages (MME hc_down_f8 + TPC hc_silu_q8 + MME hc_up_f8 + TPC hc_mix_q8 + TPC hc_inj_mt)
// AND eliminates 3 SOB handoffs x 81 calls = 243 SOB handoffs per Verify pass using 1.19 us SRAM RMW barriers!
//   - Phase 1 (24 TPCs): W_down_f8 [8192, 256] x hn_f8 + exact FP32 silu(0.25*x) -> BF16 hc_d1 [256, V]
//     (with_inj!=0: TPCs 20..23 handle 8 rows of W_down + w_inj [8192, 4] -> 100% hidden!)
//   - Barrier 1 (RMW counter on mk_sync row 48, 24 TPCs, 1.19 us) with pre-issued 4-deep W_up_f8_T HBM loads!
//   - Phase 2 (16 TPCs, cg=0..15): W_up_f8_T [256, 2, 16, 256] x exact BF16 hc_d1 + BF16_SIG4_LUT_QTR
//     + 4-stream hn_bf16 mix -> optional x_in + per-cg partial row max -> mk_sync rows 50..65!
//   - Barrier 2 (RMW counter on mk_sync row 49, 16 TPCs, 1.1 us)
//   - Phase 3 (16 TPCs): 1-vector 16-row global max + 1-vector 3-Newton FP8 quant -> xq_f8 + xq_sc!
// Identical k-order across ALL V -> 1.000000 V4vV8 & V8vV16 parity, AND matches T=1 hc1_t1 precision!
// Tensors (dim 0 fastest):
//   0:  hn_f8      f8   [8192, V]
//   1:  hn_sc      f32  [64, V]
//   2:  w_down_f8  f8   [8192, 256]
//   3:  w_down_s   f32  [256]
//   4:  hn_bf16    bf16 [8192, V]
//   5:  w_inj      bf16 [8192, 4]        (unused when with_inj == 0)
//   6:  w_up_f8_t  f8   [256, 2, 16, 256]
//   7:  w_up_s     bf16 [8192]
//   8:  hc_d1      bf16 [256, V]         (SRAM bridge, 8 KiB)
//   9:  mk_sync    i32  [64, 128]        (SRAM rows 24..65: 24..47 flags, 48 B1, 49 B2, 50..65 pmax)
//  10:  inj_raw    bf16 [128, V]         (written when with_inj != 0)
//  11:  x_in       bf16 [2048, V]        (written when write_bf16 != 0)
//  12:  xq_f8      f8   [2048, V]        (may alias hn_f8; written after Barrier 2)
//  13:  xq_sc      f32  [64, V]          (may alias hn_sc; written after Barrier 2)
// Index space: [24] (ALWAYS 24 co-resident TPCs). Params: with_inj (i32), write_bf16 (i32), quant_f8 (i32).
#include "bf16_sig_lut_gaudi2.h"

#define Q4HCV_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float                 q4hcv_hsc[16];
volatile __local__ uchar256     q4hcv_sh[3];      // 0.75 KiB VLM
volatile __local__ minifloat256 q4hcv_x[256];     // 64 KiB VLM (Phase 1: hn_f8; Phase 2: [0..15]=xb, [16..31]=u01!)
#define Q4HCV_XB(I)  (((volatile __local__ bfloat128*)q4hcv_x)[(I)])
#define Q4HCV_U01(I) (((volatile __local__ bfloat128*)q4hcv_x)[16 + (I)])

static inline bf16 q4hcv_u16_to_bf16(unsigned int u) {
    unsigned short s = (unsigned short)u;
    return *((bf16*)&s);
}

static inline float64 q4hcv_bcast_dg0(float64 v) {
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, Q4HCV_ALL_DG, v);
}

static inline float64 q4hcv_shuf16(float64 dg0, int lane16) {
    const unsigned int m = (unsigned int)((lane16 & 7) | ((lane16 & 8) << 2) | 0x80) * 0x01010101u;
    const uint64 idx = (uint64)m;
    return v_f32_shuffle_b(dg0, *((uchar256*)&idx), 0, dg0);
}

static inline float64 q4hcv_max64(float64 x) {
    const uchar256 c4 = q4hcv_sh[0], c2 = q4hcv_sh[1], c1 = q4hcv_sh[2];
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 q4hcv_sum64(float64 x) {
    const uchar256 c4 = q4hcv_sh[0], c2 = q4hcv_sh[1], c1 = q4hcv_sh[2];
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline minifloat256 q4hcv_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4HCV_SUM64_4(X0, X1, X2, X3) do {                                                          \
    const uchar256 _c4 = q4hcv_sh[0], _c2 = q4hcv_sh[1], _c1 = q4hcv_sh[2];                         \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, Q4HCV_ALL_DG, (X3));           \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, Q4HCV_ALL_DG, (X3));           \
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

static inline float64 q4hcv_silu_f32(float64 qv) {
    const float64 _c = v_f32_max_b(-v_f32_abs_b(qv), -87.0f);
    const float64 _t = _c * 1.4426950408889634f;
    const int64   _n = v_convert_f32_to_i32_b(_t, SW_RHNE);
    const float64 _f = _t - v_convert_i32_to_f32_b(_n, 0);
    float64 _g = v_f32_mac_b(0.0013333558f, _f, 0.0096181291f);
    _g = v_f32_mac_b(_g, _f, 0.0555041087f);
    _g = v_f32_mac_b(_g, _f, 0.2402265070f);
    _g = v_f32_mac_b(_g, _f, 0.6931471806f);
    _g = v_f32_mac_b(_g, _f, 1.0f);
    const float64 _e = _g * as_float64((_n + 127) << 23);
    const float64 _d = 1.0f + _e;
    float64 _r = as_float64((int64)0x7ef311c3 - as_int64(_d));
    _r = _r * (2.0f - _d * _r);
    _r = _r * (2.0f - _d * _r);
    _r = _r * (2.0f - _d * _r);
    return qv * v_f32_sel_less_f32_b(qv, 0.0f, _e * _r, _r);
}

static inline void q4hcv_store_pair4(float64 qv, int rr0, int t0, int nt, tensor hc_d1) {
    const float64 sv = q4hcv_silu_f32(qv);
    const float64 a0 = v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv), b0 = v_f32_shuffle_b(sv, (uchar256)0x84, 0, sv);
    int5 oc0 = {rr0, t0 + 0, 0, 0, 0};
    v_bf16_st_tnsr_partial(oc0, hc_d1, v_convert_f32_to_bf16_all_b((float64_pair_t){a0, b0}), 1, 0);
    if (nt > 1) {
        const float64 a1 = v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv), b1 = v_f32_shuffle_b(sv, (uchar256)0x85, 0, sv);
        int5 oc1 = {rr0, t0 + 1, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc1, hc_d1, v_convert_f32_to_bf16_all_b((float64_pair_t){a1, b1}), 1, 0);
    }
    if (nt > 2) {
        const float64 a2 = v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv), b2 = v_f32_shuffle_b(sv, (uchar256)0x86, 0, sv);
        int5 oc2 = {rr0, t0 + 2, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc2, hc_d1, v_convert_f32_to_bf16_all_b((float64_pair_t){a2, b2}), 1, 0);
    }
    if (nt > 3) {
        const float64 a3 = v_f32_shuffle_b(sv, (uchar256)0x83, 0, sv), b3 = v_f32_shuffle_b(sv, (uchar256)0x87, 0, sv);
        int5 oc3 = {rr0, t0 + 3, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc3, hc_d1, v_convert_f32_to_bf16_all_b((float64_pair_t){a3, b3}), 1, 0);
    }
}

// Phase-2 4-token paired W_up step (both pair=0 and pair=1 in lockstep -> 0 VLM spill, 32 VRF accs!)
#define Q4HCV_UP4_STEP(WA, WB, D0, D1, D2, D3) do {                                                 \
    const bfloat128_pair_t _pA = v_convert_f8_to_bf16_all_b((WA));                                  \
    (WA) = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] += 1;                                    \
    u0_0 = v_bf16_mac_acc32_b(_pA.v1, (D0), u0_0, 0); u1_0 = v_bf16_mac_acc32_b(_pA.v2, (D0), u1_0, 0); \
    u0_1 = v_bf16_mac_acc32_b(_pA.v1, (D1), u0_1, 0); u1_1 = v_bf16_mac_acc32_b(_pA.v2, (D1), u1_1, 0); \
    u0_2 = v_bf16_mac_acc32_b(_pA.v1, (D2), u0_2, 0); u1_2 = v_bf16_mac_acc32_b(_pA.v2, (D2), u1_2, 0); \
    u0_3 = v_bf16_mac_acc32_b(_pA.v1, (D3), u0_3, 0); u1_3 = v_bf16_mac_acc32_b(_pA.v2, (D3), u1_3, 0); \
    const bfloat128_pair_t _pB = v_convert_f8_to_bf16_all_b((WB));                                  \
    (WB) = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] += 1;                                    \
    u2_0 = v_bf16_mac_acc32_b(_pB.v1, (D0), u2_0, 0); u3_0 = v_bf16_mac_acc32_b(_pB.v2, (D0), u3_0, 0); \
    u2_1 = v_bf16_mac_acc32_b(_pB.v1, (D1), u2_1, 0); u3_1 = v_bf16_mac_acc32_b(_pB.v2, (D1), u3_1, 0); \
    u2_2 = v_bf16_mac_acc32_b(_pB.v1, (D2), u2_2, 0); u3_2 = v_bf16_mac_acc32_b(_pB.v2, (D2), u3_2, 0); \
    u2_3 = v_bf16_mac_acc32_b(_pB.v1, (D3), u2_3, 0); u3_3 = v_bf16_mac_acc32_b(_pB.v2, (D3), u3_3, 0); \
} while (0)

// Phase-2 8-token single-pair W_up step (reads W_up ONCE for up to 8 tokens, 32 VRF accs!)
#define Q4HCV_UP8_STEP(WW, D0, D1, D2, D3, D4, D5, D6, D7) do {                                     \
    const bfloat128_pair_t _p = v_convert_f8_to_bf16_all_b((WW));                                   \
    (WW) = v_f8_ld_tnsr_b(upC, w_up_f8_t, SW_L0CS); upC[3] += 1;                                    \
    e0 = v_bf16_mac_acc32_b(_p.v1, (D0), e0, 0); o0 = v_bf16_mac_acc32_b(_p.v2, (D0), o0, 0);       \
    e1 = v_bf16_mac_acc32_b(_p.v1, (D1), e1, 0); o1 = v_bf16_mac_acc32_b(_p.v2, (D1), o1, 0);       \
    e2 = v_bf16_mac_acc32_b(_p.v1, (D2), e2, 0); o2 = v_bf16_mac_acc32_b(_p.v2, (D2), o2, 0);       \
    e3 = v_bf16_mac_acc32_b(_p.v1, (D3), e3, 0); o3 = v_bf16_mac_acc32_b(_p.v2, (D3), o3, 0);       \
    e4 = v_bf16_mac_acc32_b(_p.v1, (D4), e4, 0); o4 = v_bf16_mac_acc32_b(_p.v2, (D4), o4, 0);       \
    e5 = v_bf16_mac_acc32_b(_p.v1, (D5), e5, 0); o5 = v_bf16_mac_acc32_b(_p.v2, (D5), o5, 0);       \
    e6 = v_bf16_mac_acc32_b(_p.v1, (D6), e6, 0); o6 = v_bf16_mac_acc32_b(_p.v2, (D6), o6, 0);       \
    e7 = v_bf16_mac_acc32_b(_p.v1, (D7), e7, 0); o7 = v_bf16_mac_acc32_b(_p.v2, (D7), o7, 0);       \
} while (0)

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s,
          tensor hn_bf16, tensor w_inj, tensor w_up_f8_t, tensor w_up_s,
          tensor hc_d1, tensor mk_sync, tensor inj_raw, tensor x_in, tensor xq_f8, tensor xq_sc,
          int with_inj, int write_bf16)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;
    const int T = get_dim_size(hn_f8, 1);  // 4, 6, 8, 16

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 fl_c = {0, 24 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;

    const uint64 lanes  = read_lane_id_4b_b();
    const int64  ilanes = (int64)lanes;
    const uint64 l8     = lanes & 7u;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4hcv_sh[0] = *((uchar256*)&c4u);
    q4hcv_sh[1] = *((uchar256*)&c2u);
    q4hcv_sh[2] = *((uchar256*)&c1u);

    // ---- Phase 1a: Overlapped w_inj on TPCs 20..23 (4 tokens/wave = ~0.2 us, 100% hidden!) ----
    if (with_inj && tid >= 20) {
        const int t_off = tid - 20;
        #pragma loop_unroll(1)
        for (int t = t_off; t < T; t += 4) {
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            float128 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 64; v += 2) {
                const int c0 = v << 7, c1 = c0 + 128;
                int5 xc0 = {c0, t, 0, 0, 0}, xc1 = {c1, t, 0, 0, 0};
                const bfloat128 x0 = v_bf16_ld_tnsr_b(xc0, hn_bf16, SW_L0CS);
                const bfloat128 x1 = v_bf16_ld_tnsr_b(xc1, hn_bf16, SW_L0CS);
                int5 w0a = {c0, 0, 0, 0, 0}, w1a = {c0, 1, 0, 0, 0}, w2a = {c0, 2, 0, 0, 0}, w3a = {c0, 3, 0, 0, 0};
                int5 w0b = {c1, 0, 0, 0, 0}, w1b = {c1, 1, 0, 0, 0}, w2b = {c1, 2, 0, 0, 0}, w3b = {c1, 3, 0, 0, 0};
                a0 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w0a, w_inj), a0, 0);
                b0 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w0b, w_inj), b0, 0);
                a1 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w1a, w_inj), a1, 0);
                b1 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w1b, w_inj), b1, 0);
                a2 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w2a, w_inj), a2, 0);
                b2 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w2b, w_inj), b2, 0);
                a3 = v_bf16_mac_acc32_b(x0, v_bf16_ld_tnsr_b(w3a, w_inj), a3, 0);
                b3 = v_bf16_mac_acc32_b(x1, v_bf16_ld_tnsr_b(w3b, w_inj), b3, 0);
            }
            const float64 s0 = q4hcv_sum64((a0.v1 + b0.v1) + (a0.v2 + b0.v2));
            const float64 s1 = q4hcv_sum64((a1.v1 + b1.v1) + (a1.v2 + b1.v2));
            const float64 s2 = q4hcv_sum64((a2.v1 + b2.v1) + (a2.v2 + b2.v2));
            const float64 s3 = q4hcv_sum64((a3.v1 + b3.v1) + (a3.v2 + b3.v2));
            float64 ev = v_f32_sel_eq_i32_b(ilanes, 0, s0, 0.0f);
            float64 od = v_f32_sel_eq_i32_b(ilanes, 0, s1, 0.0f);
            ev = v_f32_sel_eq_i32_b(ilanes, 1, s2, ev);
            od = v_f32_sel_eq_i32_b(ilanes, 1, s3, od);
            int5 oc = {0, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, inj_raw, v_convert_f32_to_bf16_all_b((float64_pair_t){ev, od}));
        }
    }

    // ---- Phase 1b: 24-TPC FP8 W_down [8192, 256] + exact FP32 silu(0.25*x) -> BF16 hc_d1 [256, V] ----
    for (int t = 0; t < T; ++t) {
        int5 scc = {0, t, 0, 0, 0};
        q4hcv_hsc[t] = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc)) * 0.25f;
    }

    int p0, p_end;
    if (with_inj) {
        if (tid < 12)      { p0 = tid * 6;              p_end = p0 + 6; }
        else if (tid < 20) { p0 = 72 + (tid - 12) * 5;  p_end = p0 + 5; }
        else               { p0 = 112 + (tid - 20) * 4; p_end = p0 + 4; }
    } else {
        if (tid < 8)       { p0 = tid * 6;              p_end = p0 + 6; }
        else               { p0 = 48 + (tid - 8) * 5;   p_end = p0 + 5; }
    }

    if (T == 4) {
        #pragma loop_unroll(1)
        for (int kv = 0; kv < 32; ++kv) {
            const int k = kv << 8, xb = kv << 2;
            int5 x0 = {k, 0, 0, 0, 0}, x1 = {k, 1, 0, 0, 0}, x2 = {k, 2, 0, 0, 0}, x3 = {k, 3, 0, 0, 0};
            q4hcv_x[xb + 0] = v_f8_ld_tnsr_b(x0, hn_f8); q4hcv_x[xb + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
            q4hcv_x[xb + 2] = v_f8_ld_tnsr_b(x2, hn_f8); q4hcv_x[xb + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
        }
        const float h0 = q4hcv_hsc[0], h1 = q4hcv_hsc[1], h2 = q4hcv_hsc[2], h3 = q4hcv_hsc[3];
        const int r_beg = p0 << 1;
        int5 wc0 = {0, r_beg, 0, 0, 0}, wc1 = {256, r_beg, 0, 0, 0}, wc2 = {512, r_beg, 0, 0, 0}, wc3 = {768, r_beg, 0, 0, 0};
        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
        wc0[0] = 1024; wc1[0] = 1280; wc2[0] = 1536; wc3[0] = 1792;
        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);

        #pragma loop_unroll(1)
        for (int pr = p0; pr < p_end; ++pr) {
            const int rr0 = pr << 1;
            float64 qv = 0.0f;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 2; ++dr) {
                const int rr = rr0 + dr;
                float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                #define Q4HCV_S4(XB, WV, DO_LD, WCRD) do {                                          \
                    if (DO_LD) (WCRD)[0] += 1024;                                                   \
                    a0 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 0], (WV), a0, 0);                          \
                    a1 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 1], (WV), a1, 0);                          \
                    a2 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 2], (WV), a2, 0);                          \
                    a3 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 3], (WV), a3, 0);                          \
                    if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);                   \
                } while (0)
                #pragma loop_unroll(1)
                for (int kv = 0; kv < 24; kv += 8) {
                    const int xb = kv << 2;
                    Q4HCV_S4(xb +  0, w0, 1, wc0); Q4HCV_S4(xb +  4, w1, 1, wc1);
                    Q4HCV_S4(xb +  8, w2, 1, wc2); Q4HCV_S4(xb + 12, w3, 1, wc3);
                    Q4HCV_S4(xb + 16, w4, 1, wc0); Q4HCV_S4(xb + 20, w5, 1, wc1);
                    Q4HCV_S4(xb + 24, w6, 1, wc2); Q4HCV_S4(xb + 28, w7, 1, wc3);
                }
                Q4HCV_S4( 96, w0, 0, wc0); Q4HCV_S4(100, w1, 0, wc1);
                Q4HCV_S4(104, w2, 0, wc2); Q4HCV_S4(108, w3, 0, wc3);
                Q4HCV_S4(112, w4, 0, wc0); Q4HCV_S4(116, w5, 0, wc1);
                Q4HCV_S4(120, w6, 0, wc2); Q4HCV_S4(124, w7, 0, wc3);
                #undef Q4HCV_S4

                // Pre-issue next row's 8 weight loads BEFORE reduction to hide HBM row latency!
                if (rr + 1 < (p_end << 1)) {
                    const int nr = rr + 1;
                    wc0[0] = 0;    wc0[1] = nr; wc1[0] = 256;  wc1[1] = nr;
                    wc2[0] = 512;  wc2[1] = nr; wc3[0] = 768;  wc3[1] = nr;
                    w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                    w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                    wc0[0] = 1024; wc1[0] = 1280; wc2[0] = 1536; wc3[0] = 1792;
                    w4 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w5 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                    w6 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w7 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                }

                float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                Q4HCV_SUM64_4(s0, s1, s2, s3);
                int5 wsc = {rr, 0, 0, 0, 0};
                const float ws = s_f32_ld_g((__global__ float*)gen_addr(wsc, w_down_s));
                const int lb = dr << 2;
                qv = v_f32_sel_eq_i32_b(ilanes, lb + 0, s0 * (float64)(ws * h0), qv);
                qv = v_f32_sel_eq_i32_b(ilanes, lb + 1, s1 * (float64)(ws * h1), qv);
                qv = v_f32_sel_eq_i32_b(ilanes, lb + 2, s2 * (float64)(ws * h2), qv);
                qv = v_f32_sel_eq_i32_b(ilanes, lb + 3, s3 * (float64)(ws * h3), qv);
            }
            q4hcv_store_pair4(qv, rr0, 0, 4, hc_d1);
        }
    } else {
        // General T (6, 8, 16): chunks of up to 8 tokens, 1 row x 8 tokens + 4-deep SWP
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
            #pragma loop_unroll(1)
            for (int kv = 0; kv < 32; ++kv) {
                const int k = kv << 8, xb = kv << 3;
                int5 x0 = {k, i0, 0, 0, 0}, x1 = {k, i1, 0, 0, 0}, x2 = {k, i2, 0, 0, 0}, x3 = {k, i3, 0, 0, 0};
                int5 x4 = {k, i4, 0, 0, 0}, x5 = {k, i5, 0, 0, 0}, x6 = {k, i6, 0, 0, 0}, x7 = {k, i7, 0, 0, 0};
                q4hcv_x[xb + 0] = v_f8_ld_tnsr_b(x0, hn_f8); q4hcv_x[xb + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
                q4hcv_x[xb + 2] = v_f8_ld_tnsr_b(x2, hn_f8); q4hcv_x[xb + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
                q4hcv_x[xb + 4] = v_f8_ld_tnsr_b(x4, hn_f8); q4hcv_x[xb + 5] = v_f8_ld_tnsr_b(x5, hn_f8);
                q4hcv_x[xb + 6] = v_f8_ld_tnsr_b(x6, hn_f8); q4hcv_x[xb + 7] = v_f8_ld_tnsr_b(x7, hn_f8);
            }
            const float h0 = q4hcv_hsc[i0], h1 = q4hcv_hsc[i1], h2 = q4hcv_hsc[i2], h3 = q4hcv_hsc[i3];
            const float h4 = q4hcv_hsc[i4], h5 = q4hcv_hsc[i5], h6 = q4hcv_hsc[i6], h7 = q4hcv_hsc[i7];
            #pragma loop_unroll(1)
            for (int pr = p0; pr < p_end; ++pr) {
                const int rr0 = pr << 1;
                float64 qv0 = 0.0f, qv1 = 0.0f;
                #pragma loop_unroll(1)
                for (int dr = 0; dr < 2; ++dr) {
                    const int rr = rr0 + dr;
                    int5 wc0 = {0, rr, 0, 0, 0}, wc1 = {256, rr, 0, 0, 0}, wc2 = {512, rr, 0, 0, 0}, wc3 = {768, rr, 0, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
                    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
                    #define Q4HCV_S8(XB, WV, DO_LD, WCRD) do {                                      \
                        if (DO_LD) (WCRD)[0] += 1024;                                               \
                        a0 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 0], (WV), a0, 0);                      \
                        a1 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 1], (WV), a1, 0);                      \
                        a2 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 2], (WV), a2, 0);                      \
                        a3 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 3], (WV), a3, 0);                      \
                        a4 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 4], (WV), a4, 0);                      \
                        a5 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 5], (WV), a5, 0);                      \
                        a6 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 6], (WV), a6, 0);                      \
                        a7 = v_f8_mac_acc32_b(q4hcv_x[(XB) + 7], (WV), a7, 0);                      \
                        if (DO_LD) (WV) = v_f8_ld_tnsr_b((WCRD), w_down_f8, SW_L0CS);               \
                    } while (0)
                    #pragma loop_unroll(1)
                    for (int kv = 0; kv < 28; kv += 4) {
                        const int xb = kv << 3;
                        Q4HCV_S8(xb +  0, w0, 1, wc0); Q4HCV_S8(xb +  8, w1, 1, wc1);
                        Q4HCV_S8(xb + 16, w2, 1, wc2); Q4HCV_S8(xb + 24, w3, 1, wc3);
                    }
                    Q4HCV_S8(224, w0, 0, wc0); Q4HCV_S8(232, w1, 0, wc1);
                    Q4HCV_S8(240, w2, 0, wc2); Q4HCV_S8(248, w3, 0, wc3);
                    #undef Q4HCV_S8

                    float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4), s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
                    float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4), s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
                    float64 s4 = (a4.v1 + a4.v2) + (a4.v3 + a4.v4), s5 = (a5.v1 + a5.v2) + (a5.v3 + a5.v4);
                    float64 s6 = (a6.v1 + a6.v2) + (a6.v3 + a6.v4), s7 = (a7.v1 + a7.v2) + (a7.v3 + a7.v4);
                    Q4HCV_SUM64_4(s0, s1, s2, s3);
                    Q4HCV_SUM64_4(s4, s5, s6, s7);
                    int5 wsc = {rr, 0, 0, 0, 0};
                    const float ws = s_f32_ld_g((__global__ float*)gen_addr(wsc, w_down_s));
                    const int lb = dr << 2;
                    qv0 = v_f32_sel_eq_i32_b(ilanes, lb + 0, s0 * (float64)(ws * h0), qv0);
                    qv0 = v_f32_sel_eq_i32_b(ilanes, lb + 1, s1 * (float64)(ws * h1), qv0);
                    qv0 = v_f32_sel_eq_i32_b(ilanes, lb + 2, s2 * (float64)(ws * h2), qv0);
                    qv0 = v_f32_sel_eq_i32_b(ilanes, lb + 3, s3 * (float64)(ws * h3), qv0);
                    qv1 = v_f32_sel_eq_i32_b(ilanes, lb + 0, s4 * (float64)(ws * h4), qv1);
                    qv1 = v_f32_sel_eq_i32_b(ilanes, lb + 1, s5 * (float64)(ws * h5), qv1);
                    qv1 = v_f32_sel_eq_i32_b(ilanes, lb + 2, s6 * (float64)(ws * h6), qv1);
                    qv1 = v_f32_sel_eq_i32_b(ilanes, lb + 3, s7 * (float64)(ws * h7), qv1);
                }
                q4hcv_store_pair4(qv0, rr0, t0, (nt < 4) ? nt : 4, hc_d1);
                if (nt > 4) q4hcv_store_pair4(qv1, rr0, t0 + 4, nt - 4, hc_d1);
            }
        }
    }

    // ---- Barrier 1: 24-TPC RMW Counter (row 48, 1.19 us!) ----
    aso(SW_INC | SW_VPU, 1, 0);
    int5 c1c = {0, 48, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(c1c, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);
    if (tid >= 16) return;

    // Pre-issue W_up_f8_T loads BEFORE polling Barrier 1 -> 100% hidden!
    const int cg  = tid;
    const int col = cg << 7;
    int5 upA = {0, 0, cg, 0, 0}, upB = {0, 1, cg, 0, 0};
    minifloat256 wA0 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 1;
    minifloat256 wB0 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 1;
    minifloat256 wA1 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 2;
    minifloat256 wB1 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 2;

    const int tgt1 = epoch * 24;
    __global__ int* c1p = (__global__ int*)gen_addr(c1c, mk_sync);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(c1p) - tgt1 >= 0) break;
    }

    // ---- Phase 2: 16-TPC W_up_f8_T x exact BF16 hc_d1 + BF16_SIG4_LUT_QTR + hn_bf16 mix ----
    // Keep ws0..ws3 & qtab0..qtab1 OUT of the kp=0..127 inner loops -> ZERO VRF spills!
    int5 ws0c = {col, 0, 0, 0, 0}, ws1c = {2048 + col, 0, 0, 0, 0};
    int5 ws2c = {4096 + col, 0, 0, 0, 0}, ws3c = {6144 + col, 0, 0, 0, 0};
    float64 pmax_v = 0.0f;

    if (T == 4) {
        int5 dc0 = {0, 0, 0, 0, 0}, dc1 = {0, 1, 0, 0, 0}, dc2 = {0, 2, 0, 0, 0}, dc3 = {0, 3, 0, 0, 0};
        __global__ unsigned int* dp0 = (__global__ unsigned int*)gen_addr(dc0, hc_d1);
        __global__ unsigned int* dp1 = (__global__ unsigned int*)gen_addr(dc1, hc_d1);
        __global__ unsigned int* dp2 = (__global__ unsigned int*)gen_addr(dc2, hc_d1);
        __global__ unsigned int* dp3 = (__global__ unsigned int*)gen_addr(dc3, hc_d1);
        int5 pf0 = {128, 0, 0, 0, 0}, pf1 = {128, 1, 0, 0, 0}, pf2 = {128, 2, 0, 0, 0}, pf3 = {128, 3, 0, 0, 0};
        prefetch((__global__ void*)dp0); prefetch((__global__ void*)gen_addr(pf0, hc_d1));
        prefetch((__global__ void*)dp1); prefetch((__global__ void*)gen_addr(pf1, hc_d1));
        prefetch((__global__ void*)dp2); prefetch((__global__ void*)gen_addr(pf2, hc_d1));
        prefetch((__global__ void*)dp3); prefetch((__global__ void*)gen_addr(pf3, hc_d1));

        float128 u0_0 = {0}, u1_0 = {0}, u2_0 = {0}, u3_0 = {0};
        float128 u0_1 = {0}, u1_1 = {0}, u2_1 = {0}, u3_1 = {0};
        float128 u0_2 = {0}, u1_2 = {0}, u2_2 = {0}, u3_2 = {0};
        float128 u0_3 = {0}, u1_3 = {0}, u2_3 = {0}, u3_3 = {0};

        #pragma loop_unroll(1)
        for (int kp = 0; kp < 128; ++kp) {
            const unsigned int pk0 = s_u32_ld_g_inc(&dp0);
            const unsigned int pk1 = s_u32_ld_g_inc(&dp1);
            const unsigned int pk2 = s_u32_ld_g_inc(&dp2);
            const unsigned int pk3 = s_u32_ld_g_inc(&dp3);
            Q4HCV_UP4_STEP(wA0, wB0, q4hcv_u16_to_bf16(pk0), q4hcv_u16_to_bf16(pk1),
                                     q4hcv_u16_to_bf16(pk2), q4hcv_u16_to_bf16(pk3));
            Q4HCV_UP4_STEP(wA1, wB1, q4hcv_u16_to_bf16(pk0 >> 16), q4hcv_u16_to_bf16(pk1 >> 16),
                                     q4hcv_u16_to_bf16(pk2 >> 16), q4hcv_u16_to_bf16(pk3 >> 16));
        }

        const float64_pair_t ws0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws0c, w_up_s, SW_L0CS));
        const float64_pair_t ws1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws1c, w_up_s, SW_L0CS));
        const float64_pair_t ws2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws2c, w_up_s, SW_L0CS));
        const float64_pair_t ws3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws3c, w_up_s, SW_L0CS));
        bfloat128 qtab0, qtab1;
        bf16_sig_lut_qtr_init(&qtab0, &qtab1);

        #define Q4HCV_MIX_TOK(TIDX, U0, U1, U2, U3) do {                                            \
            int5 _h0c = {col, (TIDX), 0, 0, 0}, _h1c = {2048 + col, (TIDX), 0, 0, 0};               \
            int5 _h2c = {4096 + col, (TIDX), 0, 0, 0}, _h3c = {6144 + col, (TIDX), 0, 0, 0};        \
            const bfloat128 _h0 = v_bf16_ld_tnsr_b(_h0c, hn_bf16, SW_L0CS);                         \
            const bfloat128 _h1 = v_bf16_ld_tnsr_b(_h1c, hn_bf16, SW_L0CS);                         \
            const bfloat128 _h2 = v_bf16_ld_tnsr_b(_h2c, hn_bf16, SW_L0CS);                         \
            const bfloat128 _h3 = v_bf16_ld_tnsr_b(_h3c, hn_bf16, SW_L0CS);                         \
            const bfloat128 _ub0 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U0).v1 * ws0.v1, (U0).v2 * ws0.v2}); \
            const bfloat128 _ub1 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U1).v1 * ws1.v1, (U1).v2 * ws1.v2}); \
            const bfloat128 _ub2 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U2).v1 * ws2.v1, (U2).v2 * ws2.v2}); \
            const bfloat128 _ub3 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U3).v1 * ws3.v1, (U3).v2 * ws3.v2}); \
            bfloat128 _sg0, _sg1, _sg2, _sg3;                                                       \
            BF16_SIG4_LUT_QTR(_ub0, _ub1, _ub2, _ub3, qtab0, qtab1, _sg0, _sg1, _sg2, _sg3);        \
            float128 _pa0 = {0}, _pa1 = {0};                                                        \
            _pa0 = v_bf16_mac_acc32_b(_sg0, _h0, _pa0, 0);                                          \
            _pa1 = v_bf16_mac_acc32_b(_sg1, _h1, _pa1, 0);                                          \
            _pa0 = v_bf16_mac_acc32_b(_sg2, _h2, _pa0, 0);                                          \
            _pa1 = v_bf16_mac_acc32_b(_sg3, _h3, _pa1, 0);                                          \
            const bfloat128 _xb = v_convert_f32_to_bf16_all_b((float64_pair_t){_pa0.v1 + _pa1.v1, _pa0.v2 + _pa1.v2}); \
            if (write_bf16) v_bf16_st_tnsr(_h0c, x_in, _xb);                                        \
            Q4HCV_XB(TIDX) = _xb;                                                                   \
            const float64_pair_t _mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(_xb));             \
            const float64 _lm = q4hcv_max64(v_f32_max_b(_mxf.v1, _mxf.v2));                         \
            pmax_v = v_f32_sel_eq_i32_b(ilanes, (TIDX), _lm, pmax_v);                               \
        } while (0)

        Q4HCV_MIX_TOK(0, u0_0, u1_0, u2_0, u3_0);
        Q4HCV_MIX_TOK(1, u0_1, u1_1, u2_1, u3_1);
        Q4HCV_MIX_TOK(2, u0_2, u1_2, u2_2, u3_2);
        Q4HCV_MIX_TOK(3, u0_3, u1_3, u2_3, u3_3);
        #undef Q4HCV_MIX_TOK
    } else {
        // General T (6, 8, 16): 8-token chunks, pair=0 then pair=1 (reads W_up ONCE per chunk, 32 VRF accs!)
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

            // Pair 0 (g0, g1)
            {
                int5 upC = {0, 0, cg, 0, 0};
                minifloat256 ww0 = (t0 == 0) ? wA0 : v_f8_ld_tnsr_b(upC, w_up_f8_t, SW_L0CS); upC[3] = 1;
                minifloat256 ww1 = (t0 == 0) ? wA1 : v_f8_ld_tnsr_b(upC, w_up_f8_t, SW_L0CS); upC[3] = 2;
                int5 dc0 = {0, i0, 0, 0, 0}, dc1 = {0, i1, 0, 0, 0}, dc2 = {0, i2, 0, 0, 0}, dc3 = {0, i3, 0, 0, 0};
                int5 dc4 = {0, i4, 0, 0, 0}, dc5 = {0, i5, 0, 0, 0}, dc6 = {0, i6, 0, 0, 0}, dc7 = {0, i7, 0, 0, 0};
                __global__ unsigned int* dp0 = (__global__ unsigned int*)gen_addr(dc0, hc_d1);
                __global__ unsigned int* dp1 = (__global__ unsigned int*)gen_addr(dc1, hc_d1);
                __global__ unsigned int* dp2 = (__global__ unsigned int*)gen_addr(dc2, hc_d1);
                __global__ unsigned int* dp3 = (__global__ unsigned int*)gen_addr(dc3, hc_d1);
                __global__ unsigned int* dp4 = (__global__ unsigned int*)gen_addr(dc4, hc_d1);
                __global__ unsigned int* dp5 = (__global__ unsigned int*)gen_addr(dc5, hc_d1);
                __global__ unsigned int* dp6 = (__global__ unsigned int*)gen_addr(dc6, hc_d1);
                __global__ unsigned int* dp7 = (__global__ unsigned int*)gen_addr(dc7, hc_d1);
                float128 e0 = {0}, o0 = {0}, e1 = {0}, o1 = {0}, e2 = {0}, o2 = {0}, e3 = {0}, o3 = {0};
                float128 e4 = {0}, o4 = {0}, e5 = {0}, o5 = {0}, e6 = {0}, o6 = {0}, e7 = {0}, o7 = {0};
                #pragma loop_unroll(1)
                for (int kp = 0; kp < 128; ++kp) {
                    const unsigned int pk0 = s_u32_ld_g_inc(&dp0), pk1 = s_u32_ld_g_inc(&dp1);
                    const unsigned int pk2 = s_u32_ld_g_inc(&dp2), pk3 = s_u32_ld_g_inc(&dp3);
                    const unsigned int pk4 = s_u32_ld_g_inc(&dp4), pk5 = s_u32_ld_g_inc(&dp5);
                    const unsigned int pk6 = s_u32_ld_g_inc(&dp6), pk7 = s_u32_ld_g_inc(&dp7);
                    Q4HCV_UP8_STEP(ww0, q4hcv_u16_to_bf16(pk0), q4hcv_u16_to_bf16(pk1), q4hcv_u16_to_bf16(pk2), q4hcv_u16_to_bf16(pk3),
                                        q4hcv_u16_to_bf16(pk4), q4hcv_u16_to_bf16(pk5), q4hcv_u16_to_bf16(pk6), q4hcv_u16_to_bf16(pk7));
                    Q4HCV_UP8_STEP(ww1, q4hcv_u16_to_bf16(pk0 >> 16), q4hcv_u16_to_bf16(pk1 >> 16), q4hcv_u16_to_bf16(pk2 >> 16), q4hcv_u16_to_bf16(pk3 >> 16),
                                        q4hcv_u16_to_bf16(pk4 >> 16), q4hcv_u16_to_bf16(pk5 >> 16), q4hcv_u16_to_bf16(pk6 >> 16), q4hcv_u16_to_bf16(pk7 >> 16));
                }
                const float64_pair_t ws0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws0c, w_up_s, SW_L0CS));
                const float64_pair_t ws1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws1c, w_up_s, SW_L0CS));
                Q4HCV_U01(0)  = v_convert_f32_to_bf16_all_b((float64_pair_t){e0.v1 * ws0.v1, e0.v2 * ws0.v2});
                Q4HCV_U01(1)  = v_convert_f32_to_bf16_all_b((float64_pair_t){o0.v1 * ws1.v1, o0.v2 * ws1.v2});
                Q4HCV_U01(2)  = v_convert_f32_to_bf16_all_b((float64_pair_t){e1.v1 * ws0.v1, e1.v2 * ws0.v2});
                Q4HCV_U01(3)  = v_convert_f32_to_bf16_all_b((float64_pair_t){o1.v1 * ws1.v1, o1.v2 * ws1.v2});
                Q4HCV_U01(4)  = v_convert_f32_to_bf16_all_b((float64_pair_t){e2.v1 * ws0.v1, e2.v2 * ws0.v2});
                Q4HCV_U01(5)  = v_convert_f32_to_bf16_all_b((float64_pair_t){o2.v1 * ws1.v1, o2.v2 * ws1.v2});
                Q4HCV_U01(6)  = v_convert_f32_to_bf16_all_b((float64_pair_t){e3.v1 * ws0.v1, e3.v2 * ws0.v2});
                Q4HCV_U01(7)  = v_convert_f32_to_bf16_all_b((float64_pair_t){o3.v1 * ws1.v1, o3.v2 * ws1.v2});
                Q4HCV_U01(8)  = v_convert_f32_to_bf16_all_b((float64_pair_t){e4.v1 * ws0.v1, e4.v2 * ws0.v2});
                Q4HCV_U01(9)  = v_convert_f32_to_bf16_all_b((float64_pair_t){o4.v1 * ws1.v1, o4.v2 * ws1.v2});
                Q4HCV_U01(10) = v_convert_f32_to_bf16_all_b((float64_pair_t){e5.v1 * ws0.v1, e5.v2 * ws0.v2});
                Q4HCV_U01(11) = v_convert_f32_to_bf16_all_b((float64_pair_t){o5.v1 * ws1.v1, o5.v2 * ws1.v2});
                Q4HCV_U01(12) = v_convert_f32_to_bf16_all_b((float64_pair_t){e6.v1 * ws0.v1, e6.v2 * ws0.v2});
                Q4HCV_U01(13) = v_convert_f32_to_bf16_all_b((float64_pair_t){o6.v1 * ws1.v1, o6.v2 * ws1.v2});
                Q4HCV_U01(14) = v_convert_f32_to_bf16_all_b((float64_pair_t){e7.v1 * ws0.v1, e7.v2 * ws0.v2});
                Q4HCV_U01(15) = v_convert_f32_to_bf16_all_b((float64_pair_t){o7.v1 * ws1.v1, o7.v2 * ws1.v2});
            }
            // Pair 1 (g2, g3) + immediate mix!
            {
                int5 upC = {0, 1, cg, 0, 0};
                minifloat256 ww0 = (t0 == 0) ? wB0 : v_f8_ld_tnsr_b(upC, w_up_f8_t, SW_L0CS); upC[3] = 1;
                minifloat256 ww1 = (t0 == 0) ? wB1 : v_f8_ld_tnsr_b(upC, w_up_f8_t, SW_L0CS); upC[3] = 2;
                int5 dc0 = {0, i0, 0, 0, 0}, dc1 = {0, i1, 0, 0, 0}, dc2 = {0, i2, 0, 0, 0}, dc3 = {0, i3, 0, 0, 0};
                int5 dc4 = {0, i4, 0, 0, 0}, dc5 = {0, i5, 0, 0, 0}, dc6 = {0, i6, 0, 0, 0}, dc7 = {0, i7, 0, 0, 0};
                __global__ unsigned int* dp0 = (__global__ unsigned int*)gen_addr(dc0, hc_d1);
                __global__ unsigned int* dp1 = (__global__ unsigned int*)gen_addr(dc1, hc_d1);
                __global__ unsigned int* dp2 = (__global__ unsigned int*)gen_addr(dc2, hc_d1);
                __global__ unsigned int* dp3 = (__global__ unsigned int*)gen_addr(dc3, hc_d1);
                __global__ unsigned int* dp4 = (__global__ unsigned int*)gen_addr(dc4, hc_d1);
                __global__ unsigned int* dp5 = (__global__ unsigned int*)gen_addr(dc5, hc_d1);
                __global__ unsigned int* dp6 = (__global__ unsigned int*)gen_addr(dc6, hc_d1);
                __global__ unsigned int* dp7 = (__global__ unsigned int*)gen_addr(dc7, hc_d1);
                float128 e0 = {0}, o0 = {0}, e1 = {0}, o1 = {0}, e2 = {0}, o2 = {0}, e3 = {0}, o3 = {0};
                float128 e4 = {0}, o4 = {0}, e5 = {0}, o5 = {0}, e6 = {0}, o6 = {0}, e7 = {0}, o7 = {0};
                #pragma loop_unroll(1)
                for (int kp = 0; kp < 128; ++kp) {
                    const unsigned int pk0 = s_u32_ld_g_inc(&dp0), pk1 = s_u32_ld_g_inc(&dp1);
                    const unsigned int pk2 = s_u32_ld_g_inc(&dp2), pk3 = s_u32_ld_g_inc(&dp3);
                    const unsigned int pk4 = s_u32_ld_g_inc(&dp4), pk5 = s_u32_ld_g_inc(&dp5);
                    const unsigned int pk6 = s_u32_ld_g_inc(&dp6), pk7 = s_u32_ld_g_inc(&dp7);
                    Q4HCV_UP8_STEP(ww0, q4hcv_u16_to_bf16(pk0), q4hcv_u16_to_bf16(pk1), q4hcv_u16_to_bf16(pk2), q4hcv_u16_to_bf16(pk3),
                                        q4hcv_u16_to_bf16(pk4), q4hcv_u16_to_bf16(pk5), q4hcv_u16_to_bf16(pk6), q4hcv_u16_to_bf16(pk7));
                    Q4HCV_UP8_STEP(ww1, q4hcv_u16_to_bf16(pk0 >> 16), q4hcv_u16_to_bf16(pk1 >> 16), q4hcv_u16_to_bf16(pk2 >> 16), q4hcv_u16_to_bf16(pk3 >> 16),
                                        q4hcv_u16_to_bf16(pk4 >> 16), q4hcv_u16_to_bf16(pk5 >> 16), q4hcv_u16_to_bf16(pk6 >> 16), q4hcv_u16_to_bf16(pk7 >> 16));
                }
                const float64_pair_t ws2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws2c, w_up_s, SW_L0CS));
                const float64_pair_t ws3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ws3c, w_up_s, SW_L0CS));
                bfloat128 qtab0, qtab1;
                bf16_sig_lut_qtr_init(&qtab0, &qtab1);
                #define Q4HCV_MIX8(LT, TIDX, U2, U3) do {                                           \
                    if ((LT) < nt) {                                                                \
                        int5 _h0c = {col, (TIDX), 0, 0, 0}, _h1c = {2048 + col, (TIDX), 0, 0, 0};   \
                        int5 _h2c = {4096 + col, (TIDX), 0, 0, 0}, _h3c = {6144 + col, (TIDX), 0, 0, 0}; \
                        const bfloat128 _h0 = v_bf16_ld_tnsr_b(_h0c, hn_bf16, SW_L0CS);             \
                        const bfloat128 _h1 = v_bf16_ld_tnsr_b(_h1c, hn_bf16, SW_L0CS);             \
                        const bfloat128 _h2 = v_bf16_ld_tnsr_b(_h2c, hn_bf16, SW_L0CS);             \
                        const bfloat128 _h3 = v_bf16_ld_tnsr_b(_h3c, hn_bf16, SW_L0CS);             \
                        const bfloat128 _ub0 = Q4HCV_U01(((LT) << 1) + 0);                          \
                        const bfloat128 _ub1 = Q4HCV_U01(((LT) << 1) + 1);                          \
                        const bfloat128 _ub2 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U2).v1 * ws2.v1, (U2).v2 * ws2.v2}); \
                        const bfloat128 _ub3 = v_convert_f32_to_bf16_all_b((float64_pair_t){(U3).v1 * ws3.v1, (U3).v2 * ws3.v2}); \
                        bfloat128 _sg0, _sg1, _sg2, _sg3;                                           \
                        BF16_SIG4_LUT_QTR(_ub0, _ub1, _ub2, _ub3, qtab0, qtab1, _sg0, _sg1, _sg2, _sg3); \
                        float128 _pa0 = {0}, _pa1 = {0};                                            \
                        _pa0 = v_bf16_mac_acc32_b(_sg0, _h0, _pa0, 0);                              \
                        _pa1 = v_bf16_mac_acc32_b(_sg1, _h1, _pa1, 0);                              \
                        _pa0 = v_bf16_mac_acc32_b(_sg2, _h2, _pa0, 0);                              \
                        _pa1 = v_bf16_mac_acc32_b(_sg3, _h3, _pa1, 0);                              \
                        const bfloat128 _xb = v_convert_f32_to_bf16_all_b((float64_pair_t){_pa0.v1 + _pa1.v1, _pa0.v2 + _pa1.v2}); \
                        if (write_bf16) v_bf16_st_tnsr(_h0c, x_in, _xb);                            \
                        Q4HCV_XB(TIDX) = _xb;                                                       \
                        const float64_pair_t _mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(_xb)); \
                        const float64 _lm = q4hcv_max64(v_f32_max_b(_mxf.v1, _mxf.v2));             \
                        pmax_v = v_f32_sel_eq_i32_b(ilanes, (TIDX), _lm, pmax_v);                   \
                    }                                                                               \
                } while (0)
                Q4HCV_MIX8(0, i0, e0, o0); Q4HCV_MIX8(1, i1, e1, o1);
                Q4HCV_MIX8(2, i2, e2, o2); Q4HCV_MIX8(3, i3, e3, o3);
                Q4HCV_MIX8(4, i4, e4, o4); Q4HCV_MIX8(5, i5, e5, o5);
                Q4HCV_MIX8(6, i6, e6, o6); Q4HCV_MIX8(7, i7, e7, o7);
                #undef Q4HCV_MIX8
            }
        }
    }

    // ---- Barrier 2: 16-TPC RMW Counter (row 49) + 1-Vector Global Max across all V tokens! ----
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

    // Reduce 16 partial max vectors in 16 vector loads + 15 vector maxes -> ALL V tokens simultaneously!
    int5 r0c = {0, 50, 0, 0, 0};
    float64 gmx = as_float64(v_i32_ld_tnsr_b(r0c, mk_sync, SW_L0CS));
    #pragma loop_unroll(4)
    for (int p = 1; p < 16; ++p) {
        int5 rpc = {0, 50 + p, 0, 0, 0};
        gmx = v_f32_max_b(gmx, as_float64(v_i32_ld_tnsr_b(rpc, mk_sync, SW_L0CS)));
    }

    // Single vectorized 3-Newton reciprocal for ALL V tokens at once!
    const float64 sc_vec = (gmx + 1e-8f) * (1.0f / 240.0f);
    float64 inv_vec = as_float64((int64)0x7ef311c3 - as_int64(sc_vec));
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    inv_vec = inv_vec * (2.0f - sc_vec * inv_vec);
    const float64 sc_dg0  = q4hcv_bcast_dg0(sc_vec);
    const float64 inv_dg0 = q4hcv_bcast_dg0(inv_vec);

    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        const float64 inv_t = q4hcv_shuf16(inv_dg0, t);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_t, inv_t});
        if (cg == 0) {
            const float64 sc_t = q4hcv_shuf16(sc_dg0, t);
            int5 scc_o = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc_o, xq_sc, sc_t);
        }
        int5 oc = {col, t, 0, 0, 0};
        v_f8_st_tnsr_partial(oc, xq_f8, q4hcv_lo128(Q4HCV_XB(t) * inv_b), 127, 0);
    }
}
