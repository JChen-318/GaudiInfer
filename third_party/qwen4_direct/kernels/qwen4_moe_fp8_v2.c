// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 Native-FP8 Phase 1 + Phase 2 TPC-C Kernels (`qwen4_moe_fp8_v2.c`)
//
// Compiled via `build_moe_fp8.py` with `-DQ4_FP8V2_KERNEL={1..7}` into 7 ultra-compact (<32 KiB L1I),
// LUT-free (`small_vlm = 0`, 80 KiB Large-VLM), `-Wall -Werror` Gaudi2 ELFs:
//   1: qwen4_fp8_vmoe_dec.o      — Whole-Expert Fused 24-TPC v_f8_mac_acc32_b Decode MoE (R in [1..12], 0 MME, 0 CPU routing!)
//   2: qwen4_fp8_vmoe_fin.o      — 24-TPC Reduce + SharedGate + SharedDown Finalize for vmoe_dec (R in [1..12])
//   3: qwen4_fp8_deq_f8_nt.o     — 8-Load Double-Buffered Peeled [N,K] Rolling-SRAM Rescaler (mode=1 w13, mode=0 w2 K-perm!)
//   4: qwen4_fp8_swiglu_quant_nt.o — Interleaved (g,u) SwiGLU + 4-Op Zero-Pack FP8 Quant + Fused h_sc*smax_dn Output!
//   5: qwen4_fp8_row_quant.o     — Dynamic Per-Row BF16 [K, R] -> fp8_143 [K, R] + F32 x_sc[R] (MoE & Phase 2 Dense!)
//   6: qwen4_fp8_col_rescale.o   — In-Place Per-Row x Per-Channel BF16 Rescale (y[n,r] *= x_sc[r] * w_s[n], Phase 2 Dense!)
//   7: qwen4_fp8_mega_fin.o      — Zero-Rescale Mega-Prefill Scatter-Reduce Finalize (fuses d_dn_sc[slot] into Mode-6!)
#pragma clang fp contract(off)

#include "direct_math.h"
#if (Q4_FP8V2_KERNEL == 4)
#include "qwen4_bf16_lut_w2.h"
#endif

#ifndef Q4_FP8V2_KERNEL
#define Q4_FP8V2_KERNEL 1
#endif

// =================================================================================================
// Shared LUT-free FP8 Packing & Scalar Math Helpers
// =================================================================================================

#if (Q4_FP8V2_KERNEL == 1 || Q4_FP8V2_KERNEL == 4 || Q4_FP8V2_KERNEL == 5 || Q4_FP8V2_KERNEL == 8 || Q4_FP8V2_KERNEL == 11)
static inline float64 fp8v2_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}
#endif

#if (Q4_FP8V2_KERNEL == 5 || Q4_FP8V2_KERNEL == 8 || Q4_FP8V2_KERNEL == 11)
static inline minifloat256 fp8v2_pack_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}
#endif

#if (Q4_FP8V2_KERNEL == 1 || Q4_FP8V2_KERNEL == 8 || Q4_FP8V2_KERNEL == 11)
static inline float128 fp8v2_sigmoid_x2(float128 zc) {
    const float64 knle = -1.4426950408889634f;
    const float64 kone =  1.0f;
    const float64 kc5  =  0.0013333558f;
    const float128 cl = {v_f32_min_b(v_f32_max_b(zc.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(zc.v2, -87.0f), 87.0f)};
    const float128 u  = v_f32_madd_x2_vvsv_b(cl, knle, 12583039.0f, knle, 0);
    const float128 nk = v_f32_madd_x2_vvsv_b(u, kone, 12583039.0f, kone, SW_NEG);
    const float128 t  = v_f32_madd_x2_b(cl, knle, nk, knle, 0);
    float128 p = v_f32_madd_x2_vvsv_b(t, kc5, 0.0096181291f, kc5, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.0555041087f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.2402265070f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.6931471806f, t.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, t.v1, 1.0f, t.v2, 0);
    const float128 pw = {as_float64(as_int64(u.v1) << 23), as_float64(as_int64(u.v2) << 23)};
    const float128 d  = v_f32_madd_x2_vvsv_b(p, pw.v1, 1.0f, pw.v2, 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}
#endif

#if (Q4_FP8V2_KERNEL == 4)
#define FP8V2_SIGMOID_X2_PAIR(Z0, Z1, S0_OUT, S1_OUT) do {                                            \
    const float64 _knle = -1.4426950408889634f;                                                       \
    const float64 _kone =  1.0f;                                                                      \
    const float64 _kc5  =  0.0013333558f;                                                             \
    const float128 _cl0 = {v_f32_min_b(v_f32_max_b((Z0).v1, -87.0f), 87.0f),                          \
                           v_f32_min_b(v_f32_max_b((Z0).v2, -87.0f), 87.0f)};                         \
    const float128 _cl1 = {v_f32_min_b(v_f32_max_b((Z1).v1, -87.0f), 87.0f),                          \
                           v_f32_min_b(v_f32_max_b((Z1).v2, -87.0f), 87.0f)};                         \
    const float128 _u0  = v_f32_madd_x2_vvsv_b(_cl0, _knle, 12583039.0f, _knle, 0);                   \
    const float128 _u1  = v_f32_madd_x2_vvsv_b(_cl1, _knle, 12583039.0f, _knle, 0);                   \
    const float128 _nk0 = v_f32_madd_x2_vvsv_b(_u0, _kone, 12583039.0f, _kone, SW_NEG);               \
    const float128 _nk1 = v_f32_madd_x2_vvsv_b(_u1, _kone, 12583039.0f, _kone, SW_NEG);               \
    const float128 _t0  = v_f32_madd_x2_b(_cl0, _knle, _nk0, _knle, 0);                               \
    const float128 _t1  = v_f32_madd_x2_b(_cl1, _knle, _nk1, _knle, 0);                               \
    float128 _p0 = v_f32_madd_x2_vvsv_b(_t0, _kc5, 0.0096181291f, _kc5, 0);                           \
    float128 _p1 = v_f32_madd_x2_vvsv_b(_t1, _kc5, 0.0096181291f, _kc5, 0);                           \
    _p0 = v_f32_madd_x2_vvsv_b(_p0, _t0.v1, 0.0555041087f, _t0.v2, 0);                                \
    _p1 = v_f32_madd_x2_vvsv_b(_p1, _t1.v1, 0.0555041087f, _t1.v2, 0);                                \
    _p0 = v_f32_madd_x2_vvsv_b(_p0, _t0.v1, 0.2402265070f, _t0.v2, 0);                                \
    _p1 = v_f32_madd_x2_vvsv_b(_p1, _t1.v1, 0.2402265070f, _t1.v2, 0);                                \
    _p0 = v_f32_madd_x2_vvsv_b(_p0, _t0.v1, 0.6931471806f, _t0.v2, 0);                                \
    _p1 = v_f32_madd_x2_vvsv_b(_p1, _t1.v1, 0.6931471806f, _t1.v2, 0);                                \
    _p0 = v_f32_madd_x2_vvsv_b(_p0, _t0.v1, 1.0f, _t0.v2, 0);                                         \
    _p1 = v_f32_madd_x2_vvsv_b(_p1, _t1.v1, 1.0f, _t1.v2, 0);                                         \
    const float128 _pw0 = {as_float64(as_int64(_u0.v1) << 23), as_float64(as_int64(_u0.v2) << 23)};   \
    const float128 _pw1 = {as_float64(as_int64(_u1.v1) << 23), as_float64(as_int64(_u1.v2) << 23)};   \
    const float128 _d0  = v_f32_madd_x2_vvsv_b(_p0, _pw0.v1, 1.0f, _pw0.v2, 0);                       \
    const float128 _d1  = v_f32_madd_x2_vvsv_b(_p1, _pw1.v1, 1.0f, _pw1.v2, 0);                       \
    float128 _e0 = {as_float64((int64)0x7ef311c3 - as_int64(_d0.v1)),                                 \
                    as_float64((int64)0x7ef311c3 - as_int64(_d0.v2))};                                \
    float128 _e1 = {as_float64((int64)0x7ef311c3 - as_int64(_d1.v1)),                                 \
                    as_float64((int64)0x7ef311c3 - as_int64(_d1.v2))};                                \
    float128 _r0 = v_f32_madd_x2_vvsv_b(_d0, _e0.v1, 2.0f, _e0.v2, SW_NEG);                           \
    float128 _r1 = v_f32_madd_x2_vvsv_b(_d1, _e1.v1, 2.0f, _e1.v2, SW_NEG);                           \
    _e0 = v_f32_mul_x2_b(_e0, _r0.v1, _r0.v2);                                                        \
    _e1 = v_f32_mul_x2_b(_e1, _r1.v1, _r1.v2);                                                        \
    _r0 = v_f32_madd_x2_vvsv_b(_d0, _e0.v1, 2.0f, _e0.v2, SW_NEG);                                    \
    _r1 = v_f32_madd_x2_vvsv_b(_d1, _e1.v1, 2.0f, _e1.v2, SW_NEG);                                    \
    _e0 = v_f32_mul_x2_b(_e0, _r0.v1, _r0.v2);                                                        \
    _e1 = v_f32_mul_x2_b(_e1, _r1.v1, _r1.v2);                                                        \
    _r0 = v_f32_madd_x2_vvsv_b(_d0, _e0.v1, 1.0f, _e0.v2, SW_NEG);                                    \
    _r1 = v_f32_madd_x2_vvsv_b(_d1, _e1.v1, 1.0f, _e1.v2, SW_NEG);                                    \
    (S0_OUT) = v_f32_mac_x2_b(_e0, _r0.v1, _r0.v2, _e0, 0);                                           \
    (S1_OUT) = v_f32_mac_x2_b(_e1, _r1.v1, _r1.v2, _e1, 0);                                           \
} while (0)
#endif

#if (Q4_FP8V2_KERNEL == 1 || Q4_FP8V2_KERNEL == 9 || Q4_FP8V2_KERNEL == 10)
static inline minifloat vmd_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

#if (Q4_FP8V2_KERNEL == 1)
static inline float64 vmd_pair_dg_f32(float s0, float s1) {
    const float64 a = (float64)s0;
    const float64 b = (float64)s1;
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a);
}
#endif
#if (Q4_FP8V2_KERNEL == 9 || Q4_FP8V2_KERNEL == 10)
static inline float64 vmd_select_ws_kb_nh(float64 ws_vec, int kb, int nh) {
    float64 w_kb;
    if      (kb == 0) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
    else if (kb == 1) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
    else if (kb == 2) w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
    else              w_kb = v_f32_mov_dual_group_all_b(ws_vec, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
    const float64 w_sw = v_f32_mov_group_b(w_kb, DM_ALL_MASK, DM_SWAP_GRP, 0);
    if (nh == 0) {
        return v_f32_mov_dual_group_all_b(w_sw, DM_ALL_MASK, 0, 1, 2, 3,
            SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, w_kb);
    } else {
        return v_f32_mov_dual_group_all_b(w_sw, DM_ALL_MASK, 0, 1, 2, 3,
            SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, w_kb);
    }
}
#endif
#endif

#if (Q4_FP8V2_KERNEL == 1 || Q4_FP8V2_KERNEL == 2 || Q4_FP8V2_KERNEL == 11)
static inline float64 vmd_combine_lo_f32(float64 a, float64 b) {
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 0, 1,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a);
}

static inline float64 vmd_combine_hi_f32(float64 a, float64 b) {
    const float64 a_lo = v_f32_mov_dual_group_all_b(a, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a);
    return v_f32_mov_dual_group_all_b(
        b, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a_lo);
}

// Interleave [A0..A31 | B0..B31] -> [A0, B0, A1, B1, ..., A31, B31] in exact FP32 lane order.
static inline float64 vmd_interleave_halves_f32(float64 x, uchar256 sh_lh, uint64 g1_mask, uint64 odd_mask) {
    const float64 x_sw = v_f32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x);
    const float64 a_ev = v_f32_mov_dual_group_all_b(x,    DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, x);
    const float64 a_od = v_f32_mov_dual_group_all_b(x_sw, DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, x_sw);
    float64 tA = v_f32_mov_dual_group_all_b(
        a_od, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, a_ev);
    const float64 tA_sw = v_f32_mov_group_b(tA, DM_ALL_MASK, DM_SWAP_GRP, tA);
    tA = as_float64(v_u32_sel_eq_u32_b(g1_mask, 8u, as_uint64(tA_sw), as_uint64(tA)));

    const float64 b_ev = v_f32_mov_dual_group_all_b(x,    DM_ALL_MASK, 2, 2, 3, 3, DM_ALL_DG, x);
    const float64 b_od = v_f32_mov_dual_group_all_b(x_sw, DM_ALL_MASK, 2, 2, 3, 3, DM_ALL_DG, x_sw);
    float64 tB = v_f32_mov_dual_group_all_b(
        b_od, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, b_ev);
    const float64 tB_sw = v_f32_mov_group_b(tB, DM_ALL_MASK, DM_SWAP_GRP, tB);
    tB = as_float64(v_u32_sel_eq_u32_b(g1_mask, 8u, as_uint64(tB_sw), as_uint64(tB)));

    const float64 sA = v_f32_shuffle_b(tA, sh_lh, 0, tA);
    const float64 sB = v_f32_shuffle_b(tB, sh_lh, 0, tB);
    return as_float64(v_u32_sel_eq_u32_b(odd_mask, 1u, as_uint64(sB), as_uint64(sA)));
}
#endif

#if (Q4_FP8V2_KERNEL == 1 || Q4_FP8V2_KERNEL == 11)
static inline minifloat256 vmd_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}
#endif

#if (Q4_FP8V2_KERNEL == 1)
static inline void vmd_store_w2_256(tensor out_ys, int n_base, int js, int t_o,
                                    float64 v0, float64 v1, float64 v2, float64 v3,
                                    uchar256 sh_lh, uint64 g1_mask, uint64 odd_mask) {
    const float64 x_ev = vmd_interleave_halves_f32(vmd_combine_lo_f32(v0, v2), sh_lh, g1_mask, odd_mask);
    const float64 x_od = vmd_interleave_halves_f32(vmd_combine_lo_f32(v1, v3), sh_lh, g1_mask, odd_mask);
    const float64 y_ev = vmd_interleave_halves_f32(vmd_combine_hi_f32(v0, v2), sh_lh, g1_mask, odd_mask);
    const float64 y_od = vmd_interleave_halves_f32(vmd_combine_hi_f32(v1, v3), sh_lh, g1_mask, odd_mask);
    int5 oc = {n_base, js, t_o, 0, 0};
    v_bf16_st_tnsr(oc, out_ys, v_convert_f32_to_bf16_all_b((float64_pair_t){x_ev, x_od}));
    oc[0] = n_base + 128;
    v_bf16_st_tnsr(oc, out_ys, v_convert_f32_to_bf16_all_b((float64_pair_t){y_ev, y_od}));
}
#endif

// =================================================================================================
// KERNEL 1: qwen4_fp8_vmoe_dec — Whole-Expert Fused 24-TPC v_f8_mac_acc32_b Decode MoE (R=1..12)
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 1)

__local__ int          vmd_eid_map[256];
__local__ int          vmd_ueid[96];
__local__ int          vmd_ucnt[96];
__local__ int          vmd_uts[96 * 12];     // packed (k << 8) | r (4.5 KiB SLM)
__local__ int          vmd_ieid[128];
__local__ int          vmd_icnt[128];
__local__ int          vmd_its[128 * 4];     // 2.0 KiB SLM
__local__ int          vmd_load[24];
__local__ int          vmd_my_items[16];
__local__ int          vmd_ets[4];
__local__ int          vmd_ejs[4];
__local__ float        vmd_exs[4];
__local__ float        vmd_as[16];
__local__ unsigned int vmd_m0[16];
__local__ unsigned int vmd_m1[16];
__local__ float64      vmd_vlm[32];          // 8 KiB VLM shared cleanly between w13 and w2

#define VMD_M1_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                               \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = vmd_b2f8((PV));                                                      \
        const minifloat _x1 = vmd_b2f8((PV) >> 8);                                                 \
        const minifloat _x2 = vmd_b2f8((PV) >> 16);                                                \
        const minifloat _x3 = vmd_b2f8((PV) >> 24);                                                \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _x1, b0, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x1, c0, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _x3, b0, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x3, c0, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMD_M2_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                           \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = vmd_b2f8((PA)),       _b0 = vmd_b2f8((PB));                          \
        const minifloat _a1 = vmd_b2f8((PA) >> 8),  _b1 = vmd_b2f8((PB) >> 8);                     \
        const minifloat _a2 = vmd_b2f8((PA) >> 16), _b2 = vmd_b2f8((PB) >> 16);                    \
        const minifloat _a3 = vmd_b2f8((PA) >> 24), _b3 = vmd_b2f8((PB) >> 24);                    \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define VMD_M4_P2(WT, WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, DO_W) do {                   \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = vmd_b2f8((P0)),       _x10 = vmd_b2f8((P1)),       _x20 = vmd_b2f8((P2)),       _x30 = vmd_b2f8((P3));       \
        b0 = v_f8_mac_acc32_b((WA), _x00, b0, 0); b1 = v_f8_mac_acc32_b((WA), _x10, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WA), _x20, b2, 0); b3 = v_f8_mac_acc32_b((WA), _x30, b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x00, c0, 0); c1 = v_f8_mac_acc32_b((UA), _x10, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UA), _x20, c2, 0); c3 = v_f8_mac_acc32_b((UA), _x30, c3, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x01 = vmd_b2f8((P0) >> 8),  _x11 = vmd_b2f8((P1) >> 8),  _x21 = vmd_b2f8((P2) >> 8),  _x31 = vmd_b2f8((P3) >> 8);  \
        b0 = v_f8_mac_acc32_b((WB), _x01, b0, 0); b1 = v_f8_mac_acc32_b((WB), _x11, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WB), _x21, b2, 0); b3 = v_f8_mac_acc32_b((WB), _x31, b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x01, c0, 0); c1 = v_f8_mac_acc32_b((UB), _x11, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UB), _x21, c2, 0); c3 = v_f8_mac_acc32_b((UB), _x31, c3, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x02 = vmd_b2f8((P0) >> 16), _x12 = vmd_b2f8((P1) >> 16), _x22 = vmd_b2f8((P2) >> 16), _x32 = vmd_b2f8((P3) >> 16); \
        b0 = v_f8_mac_acc32_b((WC), _x02, b0, 0); b1 = v_f8_mac_acc32_b((WC), _x12, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WC), _x22, b2, 0); b3 = v_f8_mac_acc32_b((WC), _x32, b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x02, c0, 0); c1 = v_f8_mac_acc32_b((UC), _x12, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UC), _x22, c2, 0); c3 = v_f8_mac_acc32_b((UC), _x32, c3, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        const minifloat _x03 = vmd_b2f8((P0) >> 24), _x13 = vmd_b2f8((P1) >> 24), _x23 = vmd_b2f8((P2) >> 24), _x33 = vmd_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b((WD), _x03, b0, 0); b1 = v_f8_mac_acc32_b((WD), _x13, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WD), _x23, b2, 0); b3 = v_f8_mac_acc32_b((WD), _x33, b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x03, c0, 0); c1 = v_f8_mac_acc32_b((UD), _x13, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UD), _x23, c2, 0); c3 = v_f8_mac_acc32_b((UD), _x33, c3, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

void main(tensor x_f8,       // 0: [2048, R] FP8_143 (SRAM)
          tensor x_sc,       // 1: [R] F32 (SRAM)
          tensor topk_idx,   // 2: [8, R] I32 (SRAM)
          tensor w13_q,      // 3: [1024, 2048, 256] FP8_143 (HBM, interleaved g/u)
          tensor w13_s,      // 4: [8, 16, 256] F32 (HBM)
          tensor w2_q,       // 5: [2048, 512, 256] FP8_143 (HBM)
          tensor w2_s,       // 6: [16, 4, 256] F32 (HBM)
          tensor act_bridge, // 7: [64, 4, 4, 24] I32 (96 KiB SRAM)
          tensor out_ys,     // 8: [2048, 8, R] BF16 (SRAM)
          int R, int salt) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || R <= 0 || R > 12) return;
    const int tid = start[1];
    if (tid < 0 || tid >= 24) return;
    cache_invalidate(SW_D);

    // 1. Deterministic in-TPC dedup + split into <=4-token work items + heavy-first LPT onto 24 TPCs!
#pragma loop_unroll(1)
    for (int e = 0; e < 256; ++e) vmd_eid_map[e] = -1;
    int n_uniq = 0;
#pragma loop_unroll(1)
    for (int r = 0; r < R; ++r) {
#pragma loop_unroll(1)
        for (int k = 0; k < 8; ++k) {
            const int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx)) & 255;
            int u = vmd_eid_map[eid];
            if (u < 0) {
                u = n_uniq++;
                vmd_eid_map[eid] = u;
                vmd_ueid[u] = eid;
                vmd_ucnt[u] = 0;
            }
            const int m = vmd_ucnt[u];
            vmd_ucnt[u] = m + 1;
            vmd_uts[u * 12 + m] = (k << 8) | r;
        }
    }

    int n_items = 0;
#pragma loop_unroll(1)
    for (int u = 0; u < n_uniq; ++u) {
        const int eid = vmd_ueid[u];
        const int tot = vmd_ucnt[u];
        int off = 0;
        while (off < tot) {
            int tk = tot - off;
            if (tk > 4) tk = 4;
            const int id = n_items++;
            vmd_ieid[id] = eid;
            vmd_icnt[id] = tk;
            for (int j = 0; j < tk; ++j) vmd_its[(id << 2) + j] = vmd_uts[u * 12 + off + j];
            off += tk;
        }
    }

    for (int t = 0; t < 24; ++t) vmd_load[t] = 0;
    int n_my = 0;
#pragma loop_unroll(1)
    for (int want_c = 4; want_c >= 1; --want_c) {
#pragma loop_unroll(1)
        for (int id = 0; id < n_items; ++id) {
            if (vmd_icnt[id] != want_c) continue;
            int best_t = 0, best_l = vmd_load[0];
            for (int t = 1; t < 24; ++t) {
                if (vmd_load[t] < best_l) { best_l = vmd_load[t]; best_t = t; }
            }
            vmd_load[best_t] += (4 + want_c);
            if (best_t == tid) vmd_my_items[n_my++] = id;
        }
    }
    if (n_my == 0) return;

    const uint64 ulanes   = read_lane_id_4b_b();
    const uint64 l8       = ulanes & 7u;
    const uint64 g1_mask  = ulanes & 8u;
    const uint64 odd_mask = ulanes & 1u;
    const uint64 c4u      = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u      = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u      = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uint64 sh_lh_u  = ((((g1_mask) >> 1) | (l8 >> 1)) | 0x80u) * 0x01010101u;
    const uchar256 c4     = *((const uchar256*)&c4u);
    const uchar256 c2     = *((const uchar256*)&c2u);
    const uchar256 c1     = *((const uchar256*)&c1u);
    const uchar256 sh_lh  = *((const uchar256*)&sh_lh_u);
    (void)salt;

#pragma loop_unroll(1)
    for (int mi = 0; mi < n_my; ++mi) {
        const int id  = vmd_my_items[mi];
        const int e   = vmd_ieid[id];
        const int cnt = vmd_icnt[id];
        for (int j = 0; j < cnt; ++j) {
            const int pk = vmd_its[(id << 2) + j];
            const int r  = pk & 255;
            vmd_ets[j] = r;
            vmd_ejs[j] = pk >> 8;
            vmd_exs[j] = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, x_sc));
            for (int kb = 0; kb < 4; ++kb) {
                int5 m0c = {33, kb, j, tid, 0}, m1c = {63, kb, j, tid, 0};
                vmd_m0[(j << 2) + kb] = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m0c, act_bridge), SW_L0CD)) ^ 0xA5A55A5Au;
                vmd_m1[(j << 2) + kb] = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m1c, act_bridge), SW_L0CD)) ^ 0x5A5AA5A5u;
            }
        }
        const int ts0 = vmd_ets[0];
        const int ts1 = (cnt > 1) ? vmd_ets[1] : ts0;
        const int ts2 = (cnt > 2) ? vmd_ets[2] : ts0;
        const int ts3 = (cnt > 3) ? vmd_ets[3] : ts2;

        // ========== STAGE 1: w13 (NG13=4 -> 2 paired iterations) + SwiGLU + FP8 Quant -> act_bridge ==========
#pragma loop_unroll(1)
        for (int grp = 0; grp < 4; grp += 2) {
            const int grp1 = grp + 1;
            const int n0 = grp << 8, n1 = grp1 << 8;
            int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
            int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);

            int5 scg0 = {grp  << 1, 0, e, 0, 0}, scu0 = {(grp  << 1) + 1, 0, e, 0, 0};
            int5 scg1 = {grp1 << 1, 0, e, 0, 0}, scu1 = {(grp1 << 1) + 1, 0, e, 0, 0};
            float sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
            float su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
            float sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
            float su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));

            if (cnt == 1) {
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
                __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                float256 a0 = {0}, d0 = {0};
#pragma loop_unroll(1)
                for (int kb = 0; kb < 16; ++kb) {
                    const int last_kb = (kb == 15);
                    float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                    if (!last_kb) {
                        scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                        n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                        n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                        n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                        n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                    }
                    float256 b0 = {0}, c0 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 7; ++s) {
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                    }
                    if (!last_kb) {
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                    } else {
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                        VMD_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                        VMD_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                    }
                    const float64 sv0 = vmd_pair_dg_f32(sg0, su0);
                    const float64 sv1 = vmd_pair_dg_f32(sg1, su1);
                    a0.v1 = v_f32_mac_b(b0.v1, sv0, a0.v1); a0.v2 = v_f32_mac_b(b0.v2, sv0, a0.v2);
                    a0.v3 = v_f32_mac_b(b0.v3, sv0, a0.v3); a0.v4 = v_f32_mac_b(b0.v4, sv0, a0.v4);
                    d0.v1 = v_f32_mac_b(c0.v1, sv1, d0.v1); d0.v2 = v_f32_mac_b(c0.v2, sv1, d0.v2);
                    d0.v3 = v_f32_mac_b(c0.v3, sv1, d0.v3); d0.v4 = v_f32_mac_b(c0.v4, sv1, d0.v4);
                    sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                }
                vmd_vlm[0]  = a0.v1; vmd_vlm[1]  = a0.v2; vmd_vlm[2]  = a0.v3; vmd_vlm[3]  = a0.v4;
                vmd_vlm[16] = d0.v1; vmd_vlm[17] = d0.v2; vmd_vlm[18] = d0.v3; vmd_vlm[19] = d0.v4;
            } else if (cnt == 2) {
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, ts1, 0, 0, 0}, x_f8);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
#pragma loop_unroll(1)
                for (int kb = 0; kb < 16; ++kb) {
                    const int last_kb = (kb == 15);
                    float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                    if (!last_kb) {
                        scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                        n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                        n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                        n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                        n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                    }
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        VMD_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                        VMD_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                    }
                    if (!last_kb) {
                        VMD_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                        VMD_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                    } else {
                        VMD_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                        VMD_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                    }
                    const float64 sv0 = vmd_pair_dg_f32(sg0, su0);
                    const float64 sv1 = vmd_pair_dg_f32(sg1, su1);
                    if (kb == 0) {
                        vmd_vlm[0]  = b0.v1 * sv0; vmd_vlm[1]  = b0.v2 * sv0; vmd_vlm[2]  = b0.v3 * sv0; vmd_vlm[3]  = b0.v4 * sv0;
                        vmd_vlm[4]  = b1.v1 * sv0; vmd_vlm[5]  = b1.v2 * sv0; vmd_vlm[6]  = b1.v3 * sv0; vmd_vlm[7]  = b1.v4 * sv0;
                        vmd_vlm[16] = c0.v1 * sv1; vmd_vlm[17] = c0.v2 * sv1; vmd_vlm[18] = c0.v3 * sv1; vmd_vlm[19] = c0.v4 * sv1;
                        vmd_vlm[20] = c1.v1 * sv1; vmd_vlm[21] = c1.v2 * sv1; vmd_vlm[22] = c1.v3 * sv1; vmd_vlm[23] = c1.v4 * sv1;
                    } else {
                        vmd_vlm[0]  = v_f32_mac_b(b0.v1, sv0, vmd_vlm[0]);  vmd_vlm[1]  = v_f32_mac_b(b0.v2, sv0, vmd_vlm[1]);
                        vmd_vlm[2]  = v_f32_mac_b(b0.v3, sv0, vmd_vlm[2]);  vmd_vlm[3]  = v_f32_mac_b(b0.v4, sv0, vmd_vlm[3]);
                        vmd_vlm[4]  = v_f32_mac_b(b1.v1, sv0, vmd_vlm[4]);  vmd_vlm[5]  = v_f32_mac_b(b1.v2, sv0, vmd_vlm[5]);
                        vmd_vlm[6]  = v_f32_mac_b(b1.v3, sv0, vmd_vlm[6]);  vmd_vlm[7]  = v_f32_mac_b(b1.v4, sv0, vmd_vlm[7]);
                        vmd_vlm[16] = v_f32_mac_b(c0.v1, sv1, vmd_vlm[16]); vmd_vlm[17] = v_f32_mac_b(c0.v2, sv1, vmd_vlm[17]);
                        vmd_vlm[18] = v_f32_mac_b(c0.v3, sv1, vmd_vlm[18]); vmd_vlm[19] = v_f32_mac_b(c0.v4, sv1, vmd_vlm[19]);
                        vmd_vlm[20] = v_f32_mac_b(c1.v1, sv1, vmd_vlm[20]); vmd_vlm[21] = v_f32_mac_b(c1.v2, sv1, vmd_vlm[21]);
                        vmd_vlm[22] = v_f32_mac_b(c1.v3, sv1, vmd_vlm[22]); vmd_vlm[23] = v_f32_mac_b(c1.v4, sv1, vmd_vlm[23]);
                    }
                    sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                }
            } else {
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, ts0, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, ts1, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){0, ts2, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){0, ts3, 0, 0, 0}, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
#pragma loop_unroll(1)
                for (int kb = 0; kb < 16; ++kb) {
                    const int last_kb = (kb == 15);
                    float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                    if (!last_kb) {
                        scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                        n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                        n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                        n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                        n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                    }
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                    float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        VMD_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                        p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                        p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                    }
                    if (!last_kb) {
                        VMD_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                        p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                        p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                    } else {
                        VMD_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 0);
                    }
                    const float64 sv0 = vmd_pair_dg_f32(sg0, su0);
                    const float64 sv1 = vmd_pair_dg_f32(sg1, su1);
                    if (kb == 0) {
                        vmd_vlm[0]  = b0.v1 * sv0; vmd_vlm[1]  = b0.v2 * sv0; vmd_vlm[2]  = b0.v3 * sv0; vmd_vlm[3]  = b0.v4 * sv0;
                        vmd_vlm[4]  = b1.v1 * sv0; vmd_vlm[5]  = b1.v2 * sv0; vmd_vlm[6]  = b1.v3 * sv0; vmd_vlm[7]  = b1.v4 * sv0;
                        vmd_vlm[8]  = b2.v1 * sv0; vmd_vlm[9]  = b2.v2 * sv0; vmd_vlm[10] = b2.v3 * sv0; vmd_vlm[11] = b2.v4 * sv0;
                        vmd_vlm[12] = b3.v1 * sv0; vmd_vlm[13] = b3.v2 * sv0; vmd_vlm[14] = b3.v3 * sv0; vmd_vlm[15] = b3.v4 * sv0;
                        vmd_vlm[16] = c0.v1 * sv1; vmd_vlm[17] = c0.v2 * sv1; vmd_vlm[18] = c0.v3 * sv1; vmd_vlm[19] = c0.v4 * sv1;
                        vmd_vlm[20] = c1.v1 * sv1; vmd_vlm[21] = c1.v2 * sv1; vmd_vlm[22] = c1.v3 * sv1; vmd_vlm[23] = c1.v4 * sv1;
                        vmd_vlm[24] = c2.v1 * sv1; vmd_vlm[25] = c2.v2 * sv1; vmd_vlm[26] = c2.v3 * sv1; vmd_vlm[27] = c2.v4 * sv1;
                        vmd_vlm[28] = c3.v1 * sv1; vmd_vlm[29] = c3.v2 * sv1; vmd_vlm[30] = c3.v3 * sv1; vmd_vlm[31] = c3.v4 * sv1;
                    } else {
                        vmd_vlm[0]  = v_f32_mac_b(b0.v1, sv0, vmd_vlm[0]);  vmd_vlm[1]  = v_f32_mac_b(b0.v2, sv0, vmd_vlm[1]);
                        vmd_vlm[2]  = v_f32_mac_b(b0.v3, sv0, vmd_vlm[2]);  vmd_vlm[3]  = v_f32_mac_b(b0.v4, sv0, vmd_vlm[3]);
                        vmd_vlm[4]  = v_f32_mac_b(b1.v1, sv0, vmd_vlm[4]);  vmd_vlm[5]  = v_f32_mac_b(b1.v2, sv0, vmd_vlm[5]);
                        vmd_vlm[6]  = v_f32_mac_b(b1.v3, sv0, vmd_vlm[6]);  vmd_vlm[7]  = v_f32_mac_b(b1.v4, sv0, vmd_vlm[7]);
                        vmd_vlm[8]  = v_f32_mac_b(b2.v1, sv0, vmd_vlm[8]);  vmd_vlm[9]  = v_f32_mac_b(b2.v2, sv0, vmd_vlm[9]);
                        vmd_vlm[10] = v_f32_mac_b(b2.v3, sv0, vmd_vlm[10]); vmd_vlm[11] = v_f32_mac_b(b2.v4, sv0, vmd_vlm[11]);
                        vmd_vlm[12] = v_f32_mac_b(b3.v1, sv0, vmd_vlm[12]); vmd_vlm[13] = v_f32_mac_b(b3.v2, sv0, vmd_vlm[13]);
                        vmd_vlm[14] = v_f32_mac_b(b3.v3, sv0, vmd_vlm[14]); vmd_vlm[15] = v_f32_mac_b(b3.v4, sv0, vmd_vlm[15]);
                        vmd_vlm[16] = v_f32_mac_b(c0.v1, sv1, vmd_vlm[16]); vmd_vlm[17] = v_f32_mac_b(c0.v2, sv1, vmd_vlm[17]);
                        vmd_vlm[18] = v_f32_mac_b(c0.v3, sv1, vmd_vlm[18]); vmd_vlm[19] = v_f32_mac_b(c0.v4, sv1, vmd_vlm[19]);
                        vmd_vlm[20] = v_f32_mac_b(c1.v1, sv1, vmd_vlm[20]); vmd_vlm[21] = v_f32_mac_b(c1.v2, sv1, vmd_vlm[21]);
                        vmd_vlm[22] = v_f32_mac_b(c1.v3, sv1, vmd_vlm[22]); vmd_vlm[23] = v_f32_mac_b(c1.v4, sv1, vmd_vlm[23]);
                        vmd_vlm[24] = v_f32_mac_b(c2.v1, sv1, vmd_vlm[24]); vmd_vlm[25] = v_f32_mac_b(c2.v2, sv1, vmd_vlm[25]);
                        vmd_vlm[26] = v_f32_mac_b(c2.v3, sv1, vmd_vlm[26]); vmd_vlm[27] = v_f32_mac_b(c2.v4, sv1, vmd_vlm[27]);
                        vmd_vlm[28] = v_f32_mac_b(c3.v1, sv1, vmd_vlm[28]); vmd_vlm[29] = v_f32_mac_b(c3.v2, sv1, vmd_vlm[29]);
                        vmd_vlm[30] = v_f32_mac_b(c3.v3, sv1, vmd_vlm[30]); vmd_vlm[31] = v_f32_mac_b(c3.v4, sv1, vmd_vlm[31]);
                    }
                    sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                }
            }

            // SwiGLU + per-128 FP8 Quant -> atomic 256B store into per-TPC act_bridge (exact linear order [0..127])!
            const int n_ep = cnt << 1;
#pragma loop_unroll(1)
            for (int ii = 0; ii < n_ep; ++ii) {
                const int g_off = (ii >= cnt) ? 1 : 0;
                const int ei    = g_off ? (ii - cnt) : ii;
                const int b     = (g_off << 4) + (ei << 2);
                const int kb_o  = grp + g_off;
                const float64 xs_ = (float64)vmd_exs[ei];
                const float64 v0_ = vmd_vlm[b + 0] * xs_;
                const float64 v1_ = vmd_vlm[b + 1] * xs_;
                const float64 v2_ = vmd_vlm[b + 2] * xs_;
                const float64 v3_ = vmd_vlm[b + 3] * xs_;
                const float128 g_ = {vmd_combine_lo_f32(v0_, v2_), vmd_combine_lo_f32(v1_, v3_)};
                const float128 u_ = {vmd_combine_hi_f32(v0_, v2_), vmd_combine_hi_f32(v1_, v3_)};
                const float128 s_ = fp8v2_sigmoid_x2(g_);
                const float128 h_ = v_f32_mul_x2_b(v_f32_mul_x2_b(g_, s_.v1, s_.v2), u_.v1, u_.v2);
                const float64 mx_ = fp8v2_max64(v_f32_max_b(v_f32_abs_b(h_.v1), v_f32_abs_b(h_.v2)), c4, c2, c1);
                const float64 scv_ = (mx_ + 1e-8f) * (1.0f / 240.0f);
                const float64 inv_ = dm_rcp(scv_);
                const float64 h_ev = vmd_interleave_halves_f32(h_.v1 * inv_, sh_lh, g1_mask, odd_mask);
                const float64 h_od = vmd_interleave_halves_f32(h_.v2 * inv_, sh_lh, g1_mask, odd_mask);
                const bfloat128 qbf = v_convert_f32_to_bf16_all_b((float64_pair_t){h_ev, h_od});
                const minifloat256 pf8 = vmd_bf16_to_f8_lo128(qbf);
                uint64 vu = *((uint64*)&pf8);
                vu = v_u32_sel_eq_u32_b(ulanes, 32u, as_uint64(scv_), vu);
                vu = v_u32_sel_eq_u32_b(ulanes, 33u, (uint64)vmd_m0[(ei << 2) + kb_o], vu);
                vu = v_u32_sel_eq_u32_b(ulanes, 63u, (uint64)vmd_m1[(ei << 2) + kb_o], vu);
                v_u32_st_tnsr((int5){0, kb_o, ei, tid, 0}, act_bridge, vu);
            }
        }

        // ========== ZERO-BARRIER HARDWARE-VERIFIED VPU->SPU BRIDGE HANDOFF ==========
#pragma loop_unroll(1)
        for (int ei = 0; ei < cnt; ++ei) {
#pragma loop_unroll(1)
            for (int kb = 0; kb < 4; ++kb) {
                const unsigned int em0 = vmd_m0[(ei << 2) + kb];
                const unsigned int em1 = vmd_m1[(ei << 2) + kb];
                int5 m0c = {33, kb, ei, tid, 0}, m1c = {63, kb, ei, tid, 0};
#pragma loop_unroll(1)
                for (int spin = 0; spin < 4096; ++spin) {
                    cache_invalidate(SW_D | SW_RST_D_PREF);
                    const unsigned int g0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m0c, act_bridge), SW_L0CD);
                    const unsigned int g1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m1c, act_bridge), SW_L0CD);
                    if (g0 == em0 && g1 == em1) break;
                }
                vmd_as[(ei << 2) + kb] = s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, ei, tid, 0}, act_bridge), SW_L0CD);
            }
        }
        cache_invalidate(SW_D | SW_RST_D_PREF);

        // ========== STAGE 2: w2 (NG2=8 -> 4 paired iterations) -> out_ys[2048, 8, R] ==========
        const int js0 = vmd_ejs[0], t0_o = vmd_ets[0];
        const int js1 = (cnt > 1) ? vmd_ejs[1] : js0, t1_o = (cnt > 1) ? vmd_ets[1] : t0_o;
        const int js2 = (cnt > 2) ? vmd_ejs[2] : js0, t2_o = (cnt > 2) ? vmd_ets[2] : t0_o;
        const int js3 = (cnt > 3) ? vmd_ejs[3] : js2, t3_o = (cnt > 3) ? vmd_ets[3] : t2_o;
        const int ei3 = (cnt == 4) ? 3 : 2;
        const int as3_off = ei3 << 2;

#pragma loop_unroll(1)
        for (int grp = 0; grp < 8; grp += 2) {
            const int grp1 = grp + 1;
            const int n0 = grp << 8, n1 = grp1 << 8;
            int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
            int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
            int5 sc0 = {grp  << 1, 0, e, 0, 0}, sc1 = {(grp  << 1) + 1, 0, e, 0, 0};
            int5 sd0 = {grp1 << 1, 0, e, 0, 0}, sd1 = {(grp1 << 1) + 1, 0, e, 0, 0};
            float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
            float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
            float wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
            float wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));

            if (cnt == 1) {
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                float256 a0 = {0}, d0 = {0};
#pragma loop_unroll(1)
                for (int kb = 0; kb < 4; ++kb) {
                    const int last_kb = (kb == 3);
                    float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                    if (!last_kb) {
                        sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                        n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                        n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                        n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    }
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, kb, 0, tid, 0}, act_bridge);
                    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                    float256 b0 = {0}, c0 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 7; ++s) {
                        VMD_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                        VMD_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                    }
                    VMD_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                    VMD_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                    if (!last_kb) {
                        VMD_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                        VMD_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
                    } else {
                        VMD_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                        VMD_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                    }
                    const float as0 = vmd_as[kb];
                    const float64 sv0 = vmd_pair_dg_f32(ws0 * as0, ws1 * as0);
                    const float64 sv1 = vmd_pair_dg_f32(wd0 * as0, wd1 * as0);
                    a0.v1 = v_f32_mac_b(b0.v1, sv0, a0.v1); a0.v2 = v_f32_mac_b(b0.v2, sv0, a0.v2);
                    a0.v3 = v_f32_mac_b(b0.v3, sv0, a0.v3); a0.v4 = v_f32_mac_b(b0.v4, sv0, a0.v4);
                    d0.v1 = v_f32_mac_b(c0.v1, sv1, d0.v1); d0.v2 = v_f32_mac_b(c0.v2, sv1, d0.v2);
                    d0.v3 = v_f32_mac_b(c0.v3, sv1, d0.v3); d0.v4 = v_f32_mac_b(c0.v4, sv1, d0.v4);
                    ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                }
                vmd_store_w2_256(out_ys, n0, js0, t0_o, a0.v1, a0.v2, a0.v3, a0.v4, sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js0, t0_o, d0.v1, d0.v2, d0.v3, d0.v4, sh_lh, g1_mask, odd_mask);
            } else if (cnt == 2) {
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
#pragma loop_unroll(1)
                for (int kb = 0; kb < 4; ++kb) {
                    const int last_kb = (kb == 3);
                    float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                    if (!last_kb) {
                        sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                        n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                        n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                        n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    }
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, kb, 0, tid, 0}, act_bridge);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, kb, 1, tid, 0}, act_bridge);
                    unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                    unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        VMD_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                        VMD_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                    }
                    if (!last_kb) {
                        VMD_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1);
                        VMD_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1);
                    } else {
                        VMD_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                        VMD_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                    }
                    const float as0 = vmd_as[kb], as1 = vmd_as[4 + kb];
                    const float64 s0 = vmd_pair_dg_f32(ws0 * as0, ws1 * as0);
                    const float64 s1 = vmd_pair_dg_f32(ws0 * as1, ws1 * as1);
                    const float64 d0s = vmd_pair_dg_f32(wd0 * as0, wd1 * as0);
                    const float64 d1s = vmd_pair_dg_f32(wd0 * as1, wd1 * as1);
                    if (kb == 0) {
                        vmd_vlm[0]  = b0.v1 * s0;  vmd_vlm[1]  = b0.v2 * s0;  vmd_vlm[2]  = b0.v3 * s0;  vmd_vlm[3]  = b0.v4 * s0;
                        vmd_vlm[4]  = b1.v1 * s1;  vmd_vlm[5]  = b1.v2 * s1;  vmd_vlm[6]  = b1.v3 * s1;  vmd_vlm[7]  = b1.v4 * s1;
                        vmd_vlm[16] = c0.v1 * d0s; vmd_vlm[17] = c0.v2 * d0s; vmd_vlm[18] = c0.v3 * d0s; vmd_vlm[19] = c0.v4 * d0s;
                        vmd_vlm[20] = c1.v1 * d1s; vmd_vlm[21] = c1.v2 * d1s; vmd_vlm[22] = c1.v3 * d1s; vmd_vlm[23] = c1.v4 * d1s;
                    } else {
                        vmd_vlm[0]  = v_f32_mac_b(b0.v1, s0,  vmd_vlm[0]);  vmd_vlm[1]  = v_f32_mac_b(b0.v2, s0,  vmd_vlm[1]);
                        vmd_vlm[2]  = v_f32_mac_b(b0.v3, s0,  vmd_vlm[2]);  vmd_vlm[3]  = v_f32_mac_b(b0.v4, s0,  vmd_vlm[3]);
                        vmd_vlm[4]  = v_f32_mac_b(b1.v1, s1,  vmd_vlm[4]);  vmd_vlm[5]  = v_f32_mac_b(b1.v2, s1,  vmd_vlm[5]);
                        vmd_vlm[6]  = v_f32_mac_b(b1.v3, s1,  vmd_vlm[6]);  vmd_vlm[7]  = v_f32_mac_b(b1.v4, s1,  vmd_vlm[7]);
                        vmd_vlm[16] = v_f32_mac_b(c0.v1, d0s, vmd_vlm[16]); vmd_vlm[17] = v_f32_mac_b(c0.v2, d0s, vmd_vlm[17]);
                        vmd_vlm[18] = v_f32_mac_b(c0.v3, d0s, vmd_vlm[18]); vmd_vlm[19] = v_f32_mac_b(c0.v4, d0s, vmd_vlm[19]);
                        vmd_vlm[20] = v_f32_mac_b(c1.v1, d1s, vmd_vlm[20]); vmd_vlm[21] = v_f32_mac_b(c1.v2, d1s, vmd_vlm[21]);
                        vmd_vlm[22] = v_f32_mac_b(c1.v3, d1s, vmd_vlm[22]); vmd_vlm[23] = v_f32_mac_b(c1.v4, d1s, vmd_vlm[23]);
                    }
                    ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                }
                vmd_store_w2_256(out_ys, n0, js0, t0_o, vmd_vlm[0],  vmd_vlm[1],  vmd_vlm[2],  vmd_vlm[3],  sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n0, js1, t1_o, vmd_vlm[4],  vmd_vlm[5],  vmd_vlm[6],  vmd_vlm[7],  sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js0, t0_o, vmd_vlm[16], vmd_vlm[17], vmd_vlm[18], vmd_vlm[19], sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js1, t1_o, vmd_vlm[20], vmd_vlm[21], vmd_vlm[22], vmd_vlm[23], sh_lh, g1_mask, odd_mask);
            } else {
#pragma loop_unroll(1)
                for (int kb = 0; kb < 4; ++kb) {
                    const int last_kb = (kb == 3);
                    float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                    if (!last_kb) {
                        sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                        n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                        n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                        n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    }
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, kb, 0,   tid, 0}, act_bridge);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, kb, 1,   tid, 0}, act_bridge);
                    __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){0, kb, 2,   tid, 0}, act_bridge);
                    __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){0, kb, ei3, tid, 0}, act_bridge);
                    unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                    unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                    float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        VMD_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                        p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                        p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                    }
                    if (!last_kb) {
                        VMD_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                    } else {
                        VMD_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 0);
                    }
                    const float as0 = vmd_as[kb], as1 = vmd_as[4 + kb], as2 = vmd_as[8 + kb], as3 = vmd_as[as3_off + kb];
                    const float64 wsv = vmd_pair_dg_f32(ws0, ws1);
                    const float64 wdv = vmd_pair_dg_f32(wd0, wd1);
                    const float64 s0 = wsv * (float64)as0, s1 = wsv * (float64)as1;
                    const float64 s2 = wsv * (float64)as2, s3 = wsv * (float64)as3;
                    const float64 d0s = wdv * (float64)as0, d1s = wdv * (float64)as1;
                    const float64 d2s = wdv * (float64)as2, d3s = wdv * (float64)as3;
                    if (kb == 0) {
                        vmd_vlm[0]  = b0.v1 * s0;  vmd_vlm[1]  = b0.v2 * s0;  vmd_vlm[2]  = b0.v3 * s0;  vmd_vlm[3]  = b0.v4 * s0;
                        vmd_vlm[4]  = b1.v1 * s1;  vmd_vlm[5]  = b1.v2 * s1;  vmd_vlm[6]  = b1.v3 * s1;  vmd_vlm[7]  = b1.v4 * s1;
                        vmd_vlm[8]  = b2.v1 * s2;  vmd_vlm[9]  = b2.v2 * s2;  vmd_vlm[10] = b2.v3 * s2;  vmd_vlm[11] = b2.v4 * s2;
                        vmd_vlm[12] = b3.v1 * s3;  vmd_vlm[13] = b3.v2 * s3;  vmd_vlm[14] = b3.v3 * s3;  vmd_vlm[15] = b3.v4 * s3;
                        vmd_vlm[16] = c0.v1 * d0s; vmd_vlm[17] = c0.v2 * d0s; vmd_vlm[18] = c0.v3 * d0s; vmd_vlm[19] = c0.v4 * d0s;
                        vmd_vlm[20] = c1.v1 * d1s; vmd_vlm[21] = c1.v2 * d1s; vmd_vlm[22] = c1.v3 * d1s; vmd_vlm[23] = c1.v4 * d1s;
                        vmd_vlm[24] = c2.v1 * d2s; vmd_vlm[25] = c2.v2 * d2s; vmd_vlm[26] = c2.v3 * d2s; vmd_vlm[27] = c2.v4 * d2s;
                        vmd_vlm[28] = c3.v1 * d3s; vmd_vlm[29] = c3.v2 * d3s; vmd_vlm[30] = c3.v3 * d3s; vmd_vlm[31] = c3.v4 * d3s;
                    } else {
                        vmd_vlm[0]  = v_f32_mac_b(b0.v1, s0,  vmd_vlm[0]);  vmd_vlm[1]  = v_f32_mac_b(b0.v2, s0,  vmd_vlm[1]);
                        vmd_vlm[2]  = v_f32_mac_b(b0.v3, s0,  vmd_vlm[2]);  vmd_vlm[3]  = v_f32_mac_b(b0.v4, s0,  vmd_vlm[3]);
                        vmd_vlm[4]  = v_f32_mac_b(b1.v1, s1,  vmd_vlm[4]);  vmd_vlm[5]  = v_f32_mac_b(b1.v2, s1,  vmd_vlm[5]);
                        vmd_vlm[6]  = v_f32_mac_b(b1.v3, s1,  vmd_vlm[6]);  vmd_vlm[7]  = v_f32_mac_b(b1.v4, s1,  vmd_vlm[7]);
                        vmd_vlm[8]  = v_f32_mac_b(b2.v1, s2,  vmd_vlm[8]);  vmd_vlm[9]  = v_f32_mac_b(b2.v2, s2,  vmd_vlm[9]);
                        vmd_vlm[10] = v_f32_mac_b(b2.v3, s2,  vmd_vlm[10]); vmd_vlm[11] = v_f32_mac_b(b2.v4, s2,  vmd_vlm[11]);
                        vmd_vlm[12] = v_f32_mac_b(b3.v1, s3,  vmd_vlm[12]); vmd_vlm[13] = v_f32_mac_b(b3.v2, s3,  vmd_vlm[13]);
                        vmd_vlm[14] = v_f32_mac_b(b3.v3, s3,  vmd_vlm[14]); vmd_vlm[15] = v_f32_mac_b(b3.v4, s3,  vmd_vlm[15]);
                        vmd_vlm[16] = v_f32_mac_b(c0.v1, d0s, vmd_vlm[16]); vmd_vlm[17] = v_f32_mac_b(c0.v2, d0s, vmd_vlm[17]);
                        vmd_vlm[18] = v_f32_mac_b(c0.v3, d0s, vmd_vlm[18]); vmd_vlm[19] = v_f32_mac_b(c0.v4, d0s, vmd_vlm[19]);
                        vmd_vlm[20] = v_f32_mac_b(c1.v1, d1s, vmd_vlm[20]); vmd_vlm[21] = v_f32_mac_b(c1.v2, d1s, vmd_vlm[21]);
                        vmd_vlm[22] = v_f32_mac_b(c1.v3, d1s, vmd_vlm[22]); vmd_vlm[23] = v_f32_mac_b(c1.v4, d1s, vmd_vlm[23]);
                        vmd_vlm[24] = v_f32_mac_b(c2.v1, d2s, vmd_vlm[24]); vmd_vlm[25] = v_f32_mac_b(c2.v2, d2s, vmd_vlm[25]);
                        vmd_vlm[26] = v_f32_mac_b(c2.v3, d2s, vmd_vlm[26]); vmd_vlm[27] = v_f32_mac_b(c2.v4, d2s, vmd_vlm[27]);
                        vmd_vlm[28] = v_f32_mac_b(c3.v1, d3s, vmd_vlm[28]); vmd_vlm[29] = v_f32_mac_b(c3.v2, d3s, vmd_vlm[29]);
                        vmd_vlm[30] = v_f32_mac_b(c3.v3, d3s, vmd_vlm[30]); vmd_vlm[31] = v_f32_mac_b(c3.v4, d3s, vmd_vlm[31]);
                    }
                    ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                }
                vmd_store_w2_256(out_ys, n0, js0, t0_o, vmd_vlm[0],  vmd_vlm[1],  vmd_vlm[2],  vmd_vlm[3],  sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n0, js1, t1_o, vmd_vlm[4],  vmd_vlm[5],  vmd_vlm[6],  vmd_vlm[7],  sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n0, js2, t2_o, vmd_vlm[8],  vmd_vlm[9],  vmd_vlm[10], vmd_vlm[11], sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js0, t0_o, vmd_vlm[16], vmd_vlm[17], vmd_vlm[18], vmd_vlm[19], sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js1, t1_o, vmd_vlm[20], vmd_vlm[21], vmd_vlm[22], vmd_vlm[23], sh_lh, g1_mask, odd_mask);
                vmd_store_w2_256(out_ys, n1, js2, t2_o, vmd_vlm[24], vmd_vlm[25], vmd_vlm[26], vmd_vlm[27], sh_lh, g1_mask, odd_mask);
                if (cnt == 4) {
                    vmd_store_w2_256(out_ys, n0, js3, t3_o, vmd_vlm[12], vmd_vlm[13], vmd_vlm[14], vmd_vlm[15], sh_lh, g1_mask, odd_mask);
                    vmd_store_w2_256(out_ys, n1, js3, t3_o, vmd_vlm[28], vmd_vlm[29], vmd_vlm[30], vmd_vlm[31], sh_lh, g1_mask, odd_mask);
                }
            }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 2: qwen4_fp8_vmoe_fin — 24-TPC Reduce + SharedGate + SharedDown Finalize (R in [1..12])
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 2)

static inline float64 vmf_sigmoid_s(float64 z) {
    const float64 cl = v_f32_min_b(v_f32_max_b(z, -87.0f), 87.0f);
    const float64 t  = cl * (-1.4426950408889634f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = v_f32_mac_b(0.0013333558f, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 d = v_f32_mac_b(p, as_float64((n + 127) << 23), 1.0f);
    return dm_rcp(d);
}

__local__ bfloat128 vmf_gw_vlm[16];  // 4 KiB VLM: hoisted in_sh_gate[2048] BF16

void main(tensor in_ys,       // 0: [2048, 8, R] BF16 (legacy) OR [256, 8, SK2, 8, R] F32 (bit 29 sk2_part, bit 28 sk2=2!)
          tensor in_topk_w,   // 1: [8, R] F32 (SRAM)
          tensor in_x,        // 2: [2048, R] BF16 (SRAM)
          tensor in_sh_gate,  // 3: [2048] BF16 (HBM)
          tensor in_sh_dn,    // 4: [2048, R] BF16 (SRAM)
          tensor out_y,       // 5: [2048, R] BF16 (SRAM s_block_out_)
          tensor in_sh_sc,    // 6: [R] F32 (SRAM, optional when split_c bit 30 set)
          tensor in_sh_ws,    // 7: [2048] F32 (HBM pre-interleaved, optional when split_c bit 30 set)
          int R, int split_c) {
    const int fp8_sh_dn = (split_c >> 30) & 1;
    const int sk2_part  = (split_c >> 29) & 1;
    const int sk2_is_2  = (split_c >> 28) & 1;
    const int bf16_perm = (split_c >> 27) & 1;
    split_c &= 0x07ffffff;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int total  = R * split_c;
    const int w_end  = (end[1] < total) ? end[1] : total;
    if (start[1] >= w_end || split_c <= 0) return;
    cache_invalidate(SW_D);

#pragma loop_unroll(1)
    for (int i = 0; i < 16; ++i) {
        vmf_gw_vlm[i] = v_bf16_ld_tnsr_b((int5){i << 7, 0, 0, 0, 0}, in_sh_gate, SW_L0CS);
    }

    const uint64 ulanes   = read_lane_id_4b_b();
    const uint64 l8       = ulanes & 7u;
    const uint64 g1_mask  = ulanes & 8u;
    const uint64 odd_mask = ulanes & 1u;
    const uint64 sh_lh_u  = ((((g1_mask) >> 1) | (l8 >> 1)) | 0x80u) * 0x01010101u;
    const uchar256 sh_lh  = *((const uchar256*)&sh_lh_u);

    const int chunk_c = 2048 / split_c;
    int cached_r = -1;
    float64 sh_sig = (float64)0.0f;
    float64 sh_sc  = (float64)1.0f;
    float w_arr[8];

#pragma loop_unroll(1)
    for (int wi = start[1]; wi < w_end; ++wi) {
        const int r  = wi / split_c;
        const int cs = wi - r * split_c;
        if (r != cached_r) {
            cached_r = r;
            float128 dot = {0.0f, 0.0f};
#pragma loop_unroll(1)
            for (int i = 0; i < 16; ++i) {
                const bfloat128 xv = v_bf16_ld_tnsr_b((int5){i << 7, r, 0, 0, 0}, in_x, SW_L0CS);
                dot = v_bf16_mac_acc32_b(xv, vmf_gw_vlm[i], dot, 0);
            }
            sh_sig = vmf_sigmoid_s(dm_row_sum(dot.v1 + dot.v2));
            if (fp8_sh_dn) {
                sh_sc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_sh_sc));
            }
            for (int k = 0; k < 8; ++k) {
                w_arr[k] = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, in_topk_w));
            }
        }
        const int c0 = cs * chunk_c;
        const int c1 = c0 + chunk_c;
        if (sk2_part || bf16_perm) {
            // Fused SK2 in {2, 4} F32 partial reduce OR permuted-BF16 [256, 8, 8, R] reduce + 1x unpermute per 256 ch!
            const int g0 = c0 >> 8;
            const int g1 = c1 >> 8;
#pragma loop_unroll(1)
            for (int g = g0; g < g1; ++g) {
                float64 p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (bf16_perm) {
#pragma loop_unroll(1)
                    for (int k = 0; k < 8; ++k) {
                        const float64 wk = (float64)w_arr[k];
                        const float128 lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   g, k, r, 0}, in_ys, SW_L0CS));
                        const float128 hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, g, k, r, 0}, in_ys, SW_L0CS));
                        p0 = v_f32_mac_b(lo.v1, wk, p0);
                        p1 = v_f32_mac_b(lo.v2, wk, p1);
                        p2 = v_f32_mac_b(hi.v1, wk, p2);
                        p3 = v_f32_mac_b(hi.v2, wk, p3);
                    }
                } else if (sk2_is_2) {
#pragma loop_unroll(1)
                    for (int k = 0; k < 8; ++k) {
                        const float64 wk = (float64)w_arr[k];
                        const float64 q0 = v_f32_ld_tnsr_b((int5){  0, g, 0, k, r}, in_ys, SW_L0CS)
                                         + v_f32_ld_tnsr_b((int5){  0, g, 1, k, r}, in_ys, SW_L0CS);
                        const float64 q1 = v_f32_ld_tnsr_b((int5){ 64, g, 0, k, r}, in_ys, SW_L0CS)
                                         + v_f32_ld_tnsr_b((int5){ 64, g, 1, k, r}, in_ys, SW_L0CS);
                        const float64 q2 = v_f32_ld_tnsr_b((int5){128, g, 0, k, r}, in_ys, SW_L0CS)
                                         + v_f32_ld_tnsr_b((int5){128, g, 1, k, r}, in_ys, SW_L0CS);
                        const float64 q3 = v_f32_ld_tnsr_b((int5){192, g, 0, k, r}, in_ys, SW_L0CS)
                                         + v_f32_ld_tnsr_b((int5){192, g, 1, k, r}, in_ys, SW_L0CS);
                        p0 = v_f32_mac_b(q0, wk, p0);
                        p1 = v_f32_mac_b(q1, wk, p1);
                        p2 = v_f32_mac_b(q2, wk, p2);
                        p3 = v_f32_mac_b(q3, wk, p3);
                    }
                } else {
#pragma loop_unroll(1)
                    for (int k = 0; k < 8; ++k) {
                        const float64 wk = (float64)w_arr[k];
                        const float64 q0 = (v_f32_ld_tnsr_b((int5){  0, g, 0, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){  0, g, 1, k, r}, in_ys, SW_L0CS))
                                         + (v_f32_ld_tnsr_b((int5){  0, g, 2, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){  0, g, 3, k, r}, in_ys, SW_L0CS));
                        const float64 q1 = (v_f32_ld_tnsr_b((int5){ 64, g, 0, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){ 64, g, 1, k, r}, in_ys, SW_L0CS))
                                         + (v_f32_ld_tnsr_b((int5){ 64, g, 2, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){ 64, g, 3, k, r}, in_ys, SW_L0CS));
                        const float64 q2 = (v_f32_ld_tnsr_b((int5){128, g, 0, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){128, g, 1, k, r}, in_ys, SW_L0CS))
                                         + (v_f32_ld_tnsr_b((int5){128, g, 2, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){128, g, 3, k, r}, in_ys, SW_L0CS));
                        const float64 q3 = (v_f32_ld_tnsr_b((int5){192, g, 0, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){192, g, 1, k, r}, in_ys, SW_L0CS))
                                         + (v_f32_ld_tnsr_b((int5){192, g, 2, k, r}, in_ys, SW_L0CS)
                                          + v_f32_ld_tnsr_b((int5){192, g, 3, k, r}, in_ys, SW_L0CS));
                        p0 = v_f32_mac_b(q0, wk, p0);
                        p1 = v_f32_mac_b(q1, wk, p1);
                        p2 = v_f32_mac_b(q2, wk, p2);
                        p3 = v_f32_mac_b(q3, wk, p3);
                    }
                }
                const float64 x_ev = vmd_interleave_halves_f32(vmd_combine_lo_f32(p0, p2), sh_lh, g1_mask, odd_mask);
                const float64 x_od = vmd_interleave_halves_f32(vmd_combine_lo_f32(p1, p3), sh_lh, g1_mask, odd_mask);
                const float64 y_ev = vmd_interleave_halves_f32(vmd_combine_hi_f32(p0, p2), sh_lh, g1_mask, odd_mask);
                const float64 y_od = vmd_interleave_halves_f32(vmd_combine_hi_f32(p1, p3), sh_lh, g1_mask, odd_mask);

                const int c_lo = g << 8;
                const int c_hi = c_lo + 128;
                float128 sd_lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c_lo, r, 0, 0, 0}, in_sh_dn, SW_L0CS));
                float128 sd_hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c_hi, r, 0, 0, 0}, in_sh_dn, SW_L0CS));
                if (fp8_sh_dn) {
                    const float64 ws0 = v_f32_ld_tnsr_b((int5){c_lo +  0, 0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    const float64 ws1 = v_f32_ld_tnsr_b((int5){c_lo + 64, 0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    const float64 ws2 = v_f32_ld_tnsr_b((int5){c_hi +  0, 0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    const float64 ws3 = v_f32_ld_tnsr_b((int5){c_hi + 64, 0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    sd_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(sd_lo, ws0 * sh_sc, ws1 * sh_sc)));
                    sd_hi = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(sd_hi, ws2 * sh_sc, ws3 * sh_sc)));
                }
                const float128 acc_lo = v_f32_mac_x2_b(sd_lo, sh_sig, sh_sig, (float128){x_ev, x_od}, 0);
                const float128 acc_hi = v_f32_mac_x2_b(sd_hi, sh_sig, sh_sig, (float128){y_ev, y_od}, 0);
                v_bf16_st_tnsr((int5){c_lo, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(acc_lo));
                v_bf16_st_tnsr((int5){c_hi, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(acc_hi));
            }
        } else {
#pragma loop_unroll(1)
            for (int c = c0; c < c1; c += 128) {
                float128 sd = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in_sh_dn, SW_L0CS));
                if (fp8_sh_dn) {
                    const float64 ws0 = v_f32_ld_tnsr_b((int5){c + 0,  0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    const float64 ws1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in_sh_ws, SW_L0CS);
                    const bfloat128 sd_bf = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(sd, ws0 * sh_sc, ws1 * sh_sc));
                    sd = v_convert_bf16_to_f32_all_b(sd_bf);
                }
                float128 acc = v_f32_mul_x2_b(sd, sh_sig, sh_sig);
                for (int k = 0; k < 8; ++k) {
                    const float64 wk = (float64)w_arr[k];
                    const float128 yk = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, k, r, 0, 0}, in_ys, SW_L0CS));
                    acc = v_f32_mac_x2_b(yk, wk, wk, acc, 0);
                }
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(acc));
            }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 3: qwen4_fp8_deq_f8_nt — 8-Load Double-Buffered Peeled [N,K] Rolling-SRAM FP8 Rescaler!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 3)

#define Q4NT_DEQ_BODY_4(Q0, Q1, Q2, Q3, O0, O1, O2, O3) do {                                        \
    const bfloat128_pair_t _p0 = v_convert_f8_to_bf16_all_b((Q0));                                  \
    const bfloat128_pair_t _p1 = v_convert_f8_to_bf16_all_b((Q1));                                  \
    const bfloat128_pair_t _p2 = v_convert_f8_to_bf16_all_b((Q2));                                  \
    const bfloat128_pair_t _p3 = v_convert_f8_to_bf16_all_b((Q3));                                  \
    const bfloat128 _a0 = _p0.v1 * rv, _a1 = _p1.v1 * rv, _a2 = _p2.v1 * rv, _a3 = _p3.v1 * rv;     \
    const bfloat128 _b0 = _p0.v2 * rv, _b1 = _p1.v2 * rv, _b2 = _p2.v2 * rv, _b3 = _p3.v2 * rv;     \
    minifloat256 _t0 = v_convert_bf16_to_f8_b(_a0, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t1 = v_convert_bf16_to_f8_b(_a1, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t2 = v_convert_bf16_to_f8_b(_a2, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t3 = v_convert_bf16_to_f8_b(_a3, 0, SW_CLIP_FP, (minifloat256)0);                 \
    (O0) = v_convert_bf16_to_f8_b(_b0, 1, SW_CLIP_FP, _t0);                                         \
    (O1) = v_convert_bf16_to_f8_b(_b1, 1, SW_CLIP_FP, _t1);                                         \
    (O2) = v_convert_bf16_to_f8_b(_b2, 1, SW_CLIP_FP, _t2);                                         \
    (O3) = v_convert_bf16_to_f8_b(_b3, 1, SW_CLIP_FP, _t3);                                         \
} while (0)

#define Q4NT_DEQ_BODY_4_SC(Q0, Q1, Q2, Q3, R0, R1, R2, R3, O0, O1, O2, O3) do {                     \
    const bfloat128_pair_t _p0 = v_convert_f8_to_bf16_all_b((Q0));                                  \
    const bfloat128_pair_t _p1 = v_convert_f8_to_bf16_all_b((Q1));                                  \
    const bfloat128_pair_t _p2 = v_convert_f8_to_bf16_all_b((Q2));                                  \
    const bfloat128_pair_t _p3 = v_convert_f8_to_bf16_all_b((Q3));                                  \
    const bfloat128 _a0 = _p0.v1 * (R0), _a1 = _p1.v1 * (R1), _a2 = _p2.v1 * (R2), _a3 = _p3.v1 * (R3); \
    const bfloat128 _b0 = _p0.v2 * (R0), _b1 = _p1.v2 * (R1), _b2 = _p2.v2 * (R2), _b3 = _p3.v2 * (R3); \
    minifloat256 _t0 = v_convert_bf16_to_f8_b(_a0, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t1 = v_convert_bf16_to_f8_b(_a1, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t2 = v_convert_bf16_to_f8_b(_a2, 0, SW_CLIP_FP, (minifloat256)0);                 \
    minifloat256 _t3 = v_convert_bf16_to_f8_b(_a3, 0, SW_CLIP_FP, (minifloat256)0);                 \
    (O0) = v_convert_bf16_to_f8_b(_b0, 1, SW_CLIP_FP, _t0);                                         \
    (O1) = v_convert_bf16_to_f8_b(_b1, 1, SW_CLIP_FP, _t1);                                         \
    (O2) = v_convert_bf16_to_f8_b(_b2, 1, SW_CLIP_FP, _t2);                                         \
    (O3) = v_convert_bf16_to_f8_b(_b3, 1, SW_CLIP_FP, _t3);                                         \
} while (0)

static inline bfloat128 q4nt_load_rv(tensor w_s, int g, int kb, int e, float inv_sm) {
    const float r0f = s_f32_ld_g((__global__ float*)gen_addr((int5){g << 1,       kb, e, 0, 0}, w_s)) * inv_sm;
    const float r1f = s_f32_ld_g((__global__ float*)gen_addr((int5){(g << 1) + 1, kb, e, 0, 0}, w_s)) * inv_sm;
    const bfloat128 r0_b = (bfloat128)(bf16)r0f;
    const bfloat128 r1_b = (bfloat128)(bf16)r1f;
    return v_bf16_mov_dual_group_all_b(
        r1_b, DM_ALL_MASK, 0, 1, 2, 3,
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, r0_b);
}

// Note: ALL inputs (w_q, w_s, w_inv_smax) are immutable HBM weights -> ZERO cache_invalidate(SW_D) needed!
// eids packed in 1 SRF: e0 | (e1<<8) | (e2<<16) | (e3<<24).
// mode bit 0: 1=w13 linear K, 0=w2 K-permuted; bit 1: 1=24-TPC zero-tail contiguous 2 KiB DRAM-row mode!
void main(tensor w_q,        // 0: [N, K, 256] FP8_143 (HBM)
          tensor w_s,        // 1: [N/128, K/128, 256] F32 (HBM)
          tensor w_inv_smax, // 2: [256] F32 (HBM)
          tensor out_slab,   // 3: [N, K, 4] FP8_143 (SRAM)
          int eids_pack, int n_exp, int mode, int N_K_pack) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || n_exp <= 0) return;

    const int N  = N_K_pack & 0xffff;
    const int K  = (N_K_pack >> 16) & 0xffff;
    const int is_linear = mode & 1;
    const int is_24tpc  = (mode >> 1) & 1;
    const int is_w13_v2 = (mode >> 2) & 1;

    int eids[4];
    eids[0] = (eids_pack >>  0) & 255;
    eids[1] = (eids_pack >>  8) & 255;
    eids[2] = (eids_pack >> 16) & 255;
    eids[3] = (eids_pack >> 24) & 255;

    // Mode 4: Zero-Spill 2KiB-Contiguous K-Permuted w13 deq (N=1024, K=2048, grid = n_exp * 32)!
    // 100% bit-exact to mode=0 (K-permuted), reads 64 contiguous 1KiB rows per tile -> ~1,034 GB/s!
    if (is_w13_v2) {
        const int total_v2 = n_exp * 32;
        const int t_end_v2 = (end[1] < total_v2) ? end[1] : total_v2;
        if (start[1] >= t_end_v2) return;
#pragma loop_unroll(1)
        for (int t = start[1]; t < t_end_v2; ++t) {
            const int bi  = t >> 5;
            const int sub = t & 31;       // 0..31 -> 64 K-rows each
            const int kb  = sub >> 1;     // 0..15
            const int k0  = sub << 6;     // 0, 64, 128, ..., 1984
            const int e   = eids[bi];
            const float inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){e, 0, 0, 0, 0}, w_inv_smax));
            const bfloat128 rv0 = q4nt_load_rv(w_s, 0, kb, e, inv_sm);
            const bfloat128 rv1 = q4nt_load_rv(w_s, 1, kb, e, inv_sm);
            const bfloat128 rv2 = q4nt_load_rv(w_s, 2, kb, e, inv_sm);
            const bfloat128 rv3 = q4nt_load_rv(w_s, 3, kb, e, inv_sm);
            const int kb_base = ((kb & ~1) << 7) | (kb & 1);
            const int ok_off  = (sub & 1) ? 128 : 0;

            int5 wc = {0, k0, e, 0, 0};
            minifloat256 q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[0] = 256;
            minifloat256 q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[0] = 512;
            minifloat256 q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[0] = 768;
            minifloat256 q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);

#pragma loop_unroll(1)
            for (int dk = 0; dk < 63; ++dk) {
                wc[1] = k0 + dk + 1;
                wc[0] =   0; minifloat256 n0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[0] = 256; minifloat256 n1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[0] = 512; minifloat256 n2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[0] = 768; minifloat256 n3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                minifloat256 o0, o1, o2, o3;
                Q4NT_DEQ_BODY_4_SC(q0, q1, q2, q3, rv0, rv1, rv2, rv3, o0, o1, o2, o3);
                int5 oc = {0, kb_base | (ok_off + (dk << 1)), bi, 0, 0};
                v_f8_st_tnsr(oc, out_slab, o0); oc[0] = 256;
                v_f8_st_tnsr(oc, out_slab, o1); oc[0] = 512;
                v_f8_st_tnsr(oc, out_slab, o2); oc[0] = 768;
                v_f8_st_tnsr(oc, out_slab, o3);
                q0 = n0; q1 = n1; q2 = n2; q3 = n3;
            }
            {
                minifloat256 o0, o1, o2, o3;
                Q4NT_DEQ_BODY_4_SC(q0, q1, q2, q3, rv0, rv1, rv2, rv3, o0, o1, o2, o3);
                int5 oc = {0, kb_base | (ok_off + (63 << 1)), bi, 0, 0};
                v_f8_st_tnsr(oc, out_slab, o0); oc[0] = 256;
                v_f8_st_tnsr(oc, out_slab, o1); oc[0] = 512;
                v_f8_st_tnsr(oc, out_slab, o2); oc[0] = 768;
                v_f8_st_tnsr(oc, out_slab, o3);
            }
        }
        return;
    }

    if (is_24tpc) {
        const int b0 = start[1];
        const int b1 = (end[1] < 24) ? end[1] : 24;
        if (b0 >= b1) return;
        const int k_shift = (K == 2048) ? 11 : 9;
        const int k_mask  = K - 1;

        if (N == 1024) {
            // w13 (N=1024, K=2048): 2 consecutive rows = 2048 B = 1 exact HBM2E DRAM row!
            // 24 TPCs split total_pairs evenly -> ZERO wave tail + 100% sequential 2 KiB bursts!
            // Supports BOTH linear K (is_linear=1) and K-permuted (is_linear=0, matching gather_quant nt_perm!)
            const int total_pairs = (n_exp * K) >> 1;
            const int r_beg = ((b0 * total_pairs) / 24) << 1;
            const int r_end = ((b1 * total_pairs) / 24) << 1;
            if (r_beg >= r_end) return;

            int cur_bi = r_beg >> k_shift;
            int cur_kl = r_beg & k_mask;
            int cur_kb = cur_kl >> 7;
            int cur_e  = eids[cur_bi];
            float inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){cur_e, 0, 0, 0, 0}, w_inv_smax));
            bfloat128 rv0 = q4nt_load_rv(w_s, 0, cur_kb, cur_e, inv_sm);
            bfloat128 rv1 = q4nt_load_rv(w_s, 1, cur_kb, cur_e, inv_sm);
            bfloat128 rv2 = q4nt_load_rv(w_s, 2, cur_kb, cur_e, inv_sm);
            bfloat128 rv3 = q4nt_load_rv(w_s, 3, cur_kb, cur_e, inv_sm);

            minifloat256 q0 = v_f8_ld_tnsr_b((int5){  0, cur_kl,     cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q1 = v_f8_ld_tnsr_b((int5){256, cur_kl,     cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q2 = v_f8_ld_tnsr_b((int5){512, cur_kl,     cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q3 = v_f8_ld_tnsr_b((int5){768, cur_kl,     cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q4 = v_f8_ld_tnsr_b((int5){  0, cur_kl + 1, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q5 = v_f8_ld_tnsr_b((int5){256, cur_kl + 1, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q6 = v_f8_ld_tnsr_b((int5){512, cur_kl + 1, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q7 = v_f8_ld_tnsr_b((int5){768, cur_kl + 1, cur_e, 0, 0}, w_q, SW_L0CS);

#pragma loop_unroll(1)
            for (int r = r_beg; r < r_end; r += 2) {
                const int nxt = r + 2;
                const int has_n = (nxt < r_end);
                const int n_bi = has_n ? (nxt >> k_shift) : cur_bi;
                const int n_kl = has_n ? (nxt & k_mask)   : cur_kl;
                const int n_e  = eids[n_bi];
                const int ok0  = is_linear ? cur_kl : (((cur_kb & ~1) << 7) | (cur_kb & 1) | ((cur_kl & 127) << 1));
                const int ok1  = is_linear ? (cur_kl + 1) : (ok0 + 2);
                minifloat256 o0, o1, o2, o3;

                Q4NT_DEQ_BODY_4_SC(q0, q1, q2, q3, rv0, rv1, rv2, rv3, o0, o1, o2, o3);
                if (has_n) {
                    q0 = v_f8_ld_tnsr_b((int5){  0, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q1 = v_f8_ld_tnsr_b((int5){256, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q2 = v_f8_ld_tnsr_b((int5){512, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q3 = v_f8_ld_tnsr_b((int5){768, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                }
                v_f8_st_tnsr((int5){  0, ok0, cur_bi, 0, 0}, out_slab, o0);
                v_f8_st_tnsr((int5){256, ok0, cur_bi, 0, 0}, out_slab, o1);
                v_f8_st_tnsr((int5){512, ok0, cur_bi, 0, 0}, out_slab, o2);
                v_f8_st_tnsr((int5){768, ok0, cur_bi, 0, 0}, out_slab, o3);

                Q4NT_DEQ_BODY_4_SC(q4, q5, q6, q7, rv0, rv1, rv2, rv3, o0, o1, o2, o3);
                if (has_n) {
                    q4 = v_f8_ld_tnsr_b((int5){  0, n_kl + 1, n_e, 0, 0}, w_q, SW_L0CS);
                    q5 = v_f8_ld_tnsr_b((int5){256, n_kl + 1, n_e, 0, 0}, w_q, SW_L0CS);
                    q6 = v_f8_ld_tnsr_b((int5){512, n_kl + 1, n_e, 0, 0}, w_q, SW_L0CS);
                    q7 = v_f8_ld_tnsr_b((int5){768, n_kl + 1, n_e, 0, 0}, w_q, SW_L0CS);
                }
                v_f8_st_tnsr((int5){  0, ok1, cur_bi, 0, 0}, out_slab, o0);
                v_f8_st_tnsr((int5){256, ok1, cur_bi, 0, 0}, out_slab, o1);
                v_f8_st_tnsr((int5){512, ok1, cur_bi, 0, 0}, out_slab, o2);
                v_f8_st_tnsr((int5){768, ok1, cur_bi, 0, 0}, out_slab, o3);

                if (has_n) {
                    const int n_kb = n_kl >> 7;
                    if (n_bi != cur_bi || n_kb != cur_kb) {
                        if (n_bi != cur_bi) {
                            cur_bi = n_bi;
                            cur_e  = n_e;
                            inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){cur_e, 0, 0, 0, 0}, w_inv_smax));
                        }
                        cur_kb = n_kb;
                        rv0 = q4nt_load_rv(w_s, 0, cur_kb, cur_e, inv_sm);
                        rv1 = q4nt_load_rv(w_s, 1, cur_kb, cur_e, inv_sm);
                        rv2 = q4nt_load_rv(w_s, 2, cur_kb, cur_e, inv_sm);
                        rv3 = q4nt_load_rv(w_s, 3, cur_kb, cur_e, inv_sm);
                    }
                    cur_kl = n_kl;
                }
            }
        } else {
            // w2 (N=2048, K=512): 1 row = 2048 B = 1 exact HBM2E DRAM row!
            // 24 TPCs split total_rows evenly -> ZERO wave tail + 100% 2 KiB bursts + exact K-perm!
            const int total_rows = n_exp * K;
            const int r_beg = (b0 * total_rows) / 24;
            const int r_end = (b1 * total_rows) / 24;
            if (r_beg >= r_end) return;

            int cur_bi = r_beg >> k_shift;
            int cur_kl = r_beg & k_mask;
            int cur_kb = cur_kl >> 7;
            int cur_e  = eids[cur_bi];
            float inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){cur_e, 0, 0, 0, 0}, w_inv_smax));
            bfloat128 rv0 = q4nt_load_rv(w_s, 0, cur_kb, cur_e, inv_sm);
            bfloat128 rv1 = q4nt_load_rv(w_s, 1, cur_kb, cur_e, inv_sm);
            bfloat128 rv2 = q4nt_load_rv(w_s, 2, cur_kb, cur_e, inv_sm);
            bfloat128 rv3 = q4nt_load_rv(w_s, 3, cur_kb, cur_e, inv_sm);
            bfloat128 rv4 = q4nt_load_rv(w_s, 4, cur_kb, cur_e, inv_sm);
            bfloat128 rv5 = q4nt_load_rv(w_s, 5, cur_kb, cur_e, inv_sm);
            bfloat128 rv6 = q4nt_load_rv(w_s, 6, cur_kb, cur_e, inv_sm);
            bfloat128 rv7 = q4nt_load_rv(w_s, 7, cur_kb, cur_e, inv_sm);

            minifloat256 q0 = v_f8_ld_tnsr_b((int5){   0, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q1 = v_f8_ld_tnsr_b((int5){ 256, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q2 = v_f8_ld_tnsr_b((int5){ 512, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q3 = v_f8_ld_tnsr_b((int5){ 768, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q4 = v_f8_ld_tnsr_b((int5){1024, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q5 = v_f8_ld_tnsr_b((int5){1280, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q6 = v_f8_ld_tnsr_b((int5){1536, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);
            minifloat256 q7 = v_f8_ld_tnsr_b((int5){1792, cur_kl, cur_e, 0, 0}, w_q, SW_L0CS);

#pragma loop_unroll(1)
            for (int r = r_beg; r < r_end; ++r) {
                const int nxt   = r + 1;
                const int has_n = (nxt < r_end);
                const int n_bi  = has_n ? (nxt >> k_shift) : cur_bi;
                const int n_kl  = has_n ? (nxt & k_mask)   : cur_kl;
                const int n_e   = eids[n_bi];
                const int ok    = is_linear ? cur_kl : (((cur_kb & ~1) << 7) | (cur_kb & 1) | ((cur_kl & 127) << 1));
                minifloat256 o0, o1, o2, o3;

                Q4NT_DEQ_BODY_4_SC(q0, q1, q2, q3, rv0, rv1, rv2, rv3, o0, o1, o2, o3);
                if (has_n) {
                    q0 = v_f8_ld_tnsr_b((int5){   0, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q1 = v_f8_ld_tnsr_b((int5){ 256, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q2 = v_f8_ld_tnsr_b((int5){ 512, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q3 = v_f8_ld_tnsr_b((int5){ 768, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                }
                v_f8_st_tnsr((int5){   0, ok, cur_bi, 0, 0}, out_slab, o0);
                v_f8_st_tnsr((int5){ 256, ok, cur_bi, 0, 0}, out_slab, o1);
                v_f8_st_tnsr((int5){ 512, ok, cur_bi, 0, 0}, out_slab, o2);
                v_f8_st_tnsr((int5){ 768, ok, cur_bi, 0, 0}, out_slab, o3);

                Q4NT_DEQ_BODY_4_SC(q4, q5, q6, q7, rv4, rv5, rv6, rv7, o0, o1, o2, o3);
                if (has_n) {
                    q4 = v_f8_ld_tnsr_b((int5){1024, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q5 = v_f8_ld_tnsr_b((int5){1280, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q6 = v_f8_ld_tnsr_b((int5){1536, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                    q7 = v_f8_ld_tnsr_b((int5){1792, n_kl, n_e, 0, 0}, w_q, SW_L0CS);
                }
                v_f8_st_tnsr((int5){1024, ok, cur_bi, 0, 0}, out_slab, o0);
                v_f8_st_tnsr((int5){1280, ok, cur_bi, 0, 0}, out_slab, o1);
                v_f8_st_tnsr((int5){1536, ok, cur_bi, 0, 0}, out_slab, o2);
                v_f8_st_tnsr((int5){1792, ok, cur_bi, 0, 0}, out_slab, o3);

                if (has_n) {
                    const int n_kb = n_kl >> 7;
                    if (n_bi != cur_bi || n_kb != cur_kb) {
                        if (n_bi != cur_bi) {
                            cur_bi = n_bi;
                            cur_e  = n_e;
                            inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){cur_e, 0, 0, 0, 0}, w_inv_smax));
                        }
                        cur_kb = n_kb;
                        rv0 = q4nt_load_rv(w_s, 0, cur_kb, cur_e, inv_sm);
                        rv1 = q4nt_load_rv(w_s, 1, cur_kb, cur_e, inv_sm);
                        rv2 = q4nt_load_rv(w_s, 2, cur_kb, cur_e, inv_sm);
                        rv3 = q4nt_load_rv(w_s, 3, cur_kb, cur_e, inv_sm);
                        rv4 = q4nt_load_rv(w_s, 4, cur_kb, cur_e, inv_sm);
                        rv5 = q4nt_load_rv(w_s, 5, cur_kb, cur_e, inv_sm);
                        rv6 = q4nt_load_rv(w_s, 6, cur_kb, cur_e, inv_sm);
                        rv7 = q4nt_load_rv(w_s, 7, cur_kb, cur_e, inv_sm);
                    }
                    cur_kl = n_kl;
                }
            }
        }
        return;
    }

    const int NG = N >> 8;   // 4 (w13: 1024) or 8 (w2: 2048)
    const int KB = K >> 7;   // 16 (w13: 2048) or 4 (w2: 512)
    const int total_tiles = n_exp * NG * KB;
    const int t_end = (end[1] < total_tiles) ? end[1] : total_tiles;

#pragma loop_unroll(1)
    for (int t = start[1]; t < t_end; ++t) {
        const int g_idx = t / KB;
        const int kb    = t - g_idx * KB;
        const int bi    = g_idx / NG;
        const int g     = g_idx - bi * NG;
        const int e     = eids[bi];
        const float inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){e, 0, 0, 0, 0}, w_inv_smax));
        const bfloat128 rv = q4nt_load_rv(w_s, g, kb, e, inv_sm);

        const int n0 = g << 8;
        const int k0 = kb << 7;
        int5 wc = {n0, k0, e, 0, 0};
        int5 oc = {n0, k0, bi, 0, 0};

        minifloat256 q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 1;
        minifloat256 q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 2;
        minifloat256 q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 3;
        minifloat256 q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 4;
        minifloat256 q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 5;
        minifloat256 q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 6;
        minifloat256 q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS); wc[1] = k0 + 7;
        minifloat256 q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);

        if (is_linear) {
#pragma loop_unroll(1)
            for (int ks = 0; ks < 120; ks += 8) {
                const int k = k0 + ks;
                minifloat256 o0, o1, o2, o3;
                Q4NT_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                wc[1] = k + 8;  q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 9;  q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 10; q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 11; q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                oc[1] = k + 0; v_f8_st_tnsr(oc, out_slab, o0);
                oc[1] = k + 1; v_f8_st_tnsr(oc, out_slab, o1);
                oc[1] = k + 2; v_f8_st_tnsr(oc, out_slab, o2);
                oc[1] = k + 3; v_f8_st_tnsr(oc, out_slab, o3);

                Q4NT_DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                wc[1] = k + 12; q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 13; q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 14; q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 15; q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                oc[1] = k + 4; v_f8_st_tnsr(oc, out_slab, o0);
                oc[1] = k + 5; v_f8_st_tnsr(oc, out_slab, o1);
                oc[1] = k + 6; v_f8_st_tnsr(oc, out_slab, o2);
                oc[1] = k + 7; v_f8_st_tnsr(oc, out_slab, o3);
            }
            minifloat256 o0, o1, o2, o3;
            Q4NT_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
            oc[1] = k0 + 120; v_f8_st_tnsr(oc, out_slab, o0);
            oc[1] = k0 + 121; v_f8_st_tnsr(oc, out_slab, o1);
            oc[1] = k0 + 122; v_f8_st_tnsr(oc, out_slab, o2);
            oc[1] = k0 + 123; v_f8_st_tnsr(oc, out_slab, o3);
            Q4NT_DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
            oc[1] = k0 + 124; v_f8_st_tnsr(oc, out_slab, o0);
            oc[1] = k0 + 125; v_f8_st_tnsr(oc, out_slab, o1);
            oc[1] = k0 + 126; v_f8_st_tnsr(oc, out_slab, o2);
            oc[1] = k0 + 127; v_f8_st_tnsr(oc, out_slab, o3);
        } else {
            // Exact stride-2 K-permutation matching 2-op direct v_convert_bf16_to_f8_b (works for BOTH K=512 & K=2048!):
            //   kb=2p -> 256*p + 2*ks, kb=2p+1 -> 256*p + 1 + 2*ks!
            const int kb_base = ((kb & ~1) << 7) | (kb & 1);
#pragma loop_unroll(1)
            for (int ks = 0; ks < 120; ks += 8) {
                const int k  = k0 + ks;
                const int ok = kb_base | (ks << 1);
                minifloat256 o0, o1, o2, o3;
                Q4NT_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
                wc[1] = k + 8;  q0 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 9;  q1 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 10; q2 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 11; q3 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                oc[1] = ok + 0;  v_f8_st_tnsr(oc, out_slab, o0);
                oc[1] = ok + 2;  v_f8_st_tnsr(oc, out_slab, o1);
                oc[1] = ok + 4;  v_f8_st_tnsr(oc, out_slab, o2);
                oc[1] = ok + 6;  v_f8_st_tnsr(oc, out_slab, o3);

                Q4NT_DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
                wc[1] = k + 12; q4 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 13; q5 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 14; q6 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                wc[1] = k + 15; q7 = v_f8_ld_tnsr_b(wc, w_q, SW_L0CS);
                oc[1] = ok + 8;  v_f8_st_tnsr(oc, out_slab, o0);
                oc[1] = ok + 10; v_f8_st_tnsr(oc, out_slab, o1);
                oc[1] = ok + 12; v_f8_st_tnsr(oc, out_slab, o2);
                oc[1] = ok + 14; v_f8_st_tnsr(oc, out_slab, o3);
            }
            const int ok = kb_base | (120 << 1);
            minifloat256 o0, o1, o2, o3;
            Q4NT_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);
            oc[1] = ok + 0;  v_f8_st_tnsr(oc, out_slab, o0);
            oc[1] = ok + 2;  v_f8_st_tnsr(oc, out_slab, o1);
            oc[1] = ok + 4;  v_f8_st_tnsr(oc, out_slab, o2);
            oc[1] = ok + 6;  v_f8_st_tnsr(oc, out_slab, o3);
            Q4NT_DEQ_BODY_4(q4, q5, q6, q7, o0, o1, o2, o3);
            oc[1] = ok + 8;  v_f8_st_tnsr(oc, out_slab, o0);
            oc[1] = ok + 10; v_f8_st_tnsr(oc, out_slab, o1);
            oc[1] = ok + 12; v_f8_st_tnsr(oc, out_slab, o2);
            oc[1] = ok + 14; v_f8_st_tnsr(oc, out_slab, o3);
        }
    }
}
#endif

// =================================================================================================
// KERNEL 4: qwen4_fp8_swiglu_quant_nt — 8-Row Interleaved Packed-DG + 2-Row Emit + 24-TPC Balanced!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 4)

__local__ int       swnt_bcnt[16];
__local__ int       swnt_seg_cb[32];
__local__ int       swnt_seg_rb[32];
__local__ int       swnt_seg_lo[32];
__local__ int       swnt_seg_len[32];
__local__ float     swnt_sc[8];
__local__ int       swnt_tj[8];
__local__ bfloat128 swnt_vlm[32];  // 8 KiB VLM: 8 rows x 4 BF16 vecs
__local__ bfloat128 swnt_mx[8];    // 2 KiB VLM: 8 rows x per-lane abs-max
__local__ bfloat128 swnt_inv[8];   // 2 KiB VLM: 8 rows x inv_b

#define SWNT_LOAD8_ROW(CI, M_ROW, G0, U0, G1, U1, G2, U2, G3, U3) do {                                  \
    (CI)[1] = (M_ROW);                                                                                  \
    (CI)[0] =   0; (G0) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 128; (U0) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 256; (G1) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 384; (U1) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 512; (G2) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 640; (U2) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 768; (G3) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
    (CI)[0] = 896; (U3) = v_bf16_ld_tnsr_b((CI), in_gu, SW_L0CS);                                       \
} while (0)

#define SWNT_EVAL_ROW(RG0, RU0, RG1, RU1, RG2, RU2, RG3, RU3, SC_BF, H0, H1, H2, H3, MX_BF) do {        \
    const bfloat128 _g0  = v_bf16_mul_b((RG0), (SC_BF));                                                \
    const bfloat128 _g1  = v_bf16_mul_b((RG1), (SC_BF));                                                \
    const bfloat128 _g2  = v_bf16_mul_b((RG2), (SC_BF));                                                \
    const bfloat128 _g3  = v_bf16_mul_b((RG3), (SC_BF));                                                \
    const bfloat128 _gu0 = v_bf16_mul_b(_g0, (RU0));                                                    \
    const bfloat128 _gu1 = v_bf16_mul_b(_g1, (RU1));                                                    \
    const bfloat128 _gu2 = v_bf16_mul_b(_g2, (RU2));                                                    \
    const bfloat128 _gu3 = v_bf16_mul_b(_g3, (RU3));                                                    \
    bfloat128 _s0, _s1, _s2, _s3;                                                                       \
    Q4_BF16_SIG6_4(_g0, _g1, _g2, _g3, tc0, tc1, k272, _s0, _s1, _s2, _s3);                             \
    (H0) = v_bf16_mul_b(_gu0, _s0);                                                                     \
    (H1) = v_bf16_mul_b(_gu1, _s1);                                                                     \
    (H2) = v_bf16_mul_b(_gu2, _s2);                                                                     \
    (H3) = v_bf16_mul_b(_gu3, _s3);                                                                     \
    (MX_BF) = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b((H0)), v_bf16_abs_b((H1))),                        \
                           v_bf16_max_b(v_bf16_abs_b((H2)), v_bf16_abs_b((H3))));                       \
} while (0)

#define SWNT_PACK4_MAX(M0, M1, M2, M3, P_OUT) do {                                                      \
    const float64_pair_t _p0 = v_convert_bf16_to_f32_all_b((M0));                                       \
    const float64_pair_t _p1 = v_convert_bf16_to_f32_all_b((M1));                                       \
    const float64_pair_t _p2 = v_convert_bf16_to_f32_all_b((M2));                                       \
    const float64_pair_t _p3 = v_convert_bf16_to_f32_all_b((M3));                                       \
    float64 _f0 = v_f32_max_b(_p0.v1, _p0.v2), _f1 = v_f32_max_b(_p1.v1, _p1.v2);                       \
    float64 _f2 = v_f32_max_b(_p2.v1, _p2.v2), _f3 = v_f32_max_b(_p3.v1, _p3.v2);                       \
    float64 _t0 = v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());  \
    float64 _t1 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());  \
    float64 _t2 = v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());  \
    float64 _t3 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());  \
    _f0 = v_f32_max_b(_f0, _t0); _f1 = v_f32_max_b(_f1, _t1);                                           \
    _f2 = v_f32_max_b(_f2, _t2); _f3 = v_f32_max_b(_f3, _t3);                                           \
    _t0 = v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());          \
    _t1 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());          \
    _t2 = v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());          \
    _t3 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());          \
    _f0 = v_f32_max_b(_f0, _t0); _f1 = v_f32_max_b(_f1, _t1);                                           \
    _f2 = v_f32_max_b(_f2, _t2); _f3 = v_f32_max_b(_f3, _t3);                                           \
    const float64 _f01 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 0, 1, 2, 3,                       \
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1, _f0);                                                  \
    const float64 _f23 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 0, 1, 2, 3,                       \
        SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f2);                                                  \
    (P_OUT) = v_f32_mov_dual_group_all_b(_f23, DM_ALL_MASK, 0, 1, 2, 3,                                 \
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f01);       \
} while (0)

#define SWNT_PACK4_SC(S0, S1, S2, S3, OUT_V) do {                                                       \
    const float64 _a01 = v_f32_mov_dual_group_all_b((float64)(S1), DM_ALL_MASK, 0, 1, 2, 3,             \
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1, (float64)(S0));                                        \
    const float64 _a23 = v_f32_mov_dual_group_all_b((float64)(S3), DM_ALL_MASK, 0, 1, 2, 3,             \
        SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, (float64)(S2));                                        \
    (OUT_V) = v_f32_mov_dual_group_all_b(_a23, DM_ALL_MASK, 0, 1, 2, 3,                                 \
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _a01);       \
} while (0)

#define SWNT_STORE4_DNSC(DN_V, TJ_OFF, M_ROW) do {                                                      \
    const float64 _d1 = v_f32_mov_dual_group_all_b((DN_V), DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, q4_undef_f32()); \
    const float64 _d2 = v_f32_mov_dual_group_all_b((DN_V), DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, q4_undef_f32()); \
    const float64 _d3 = v_f32_mov_dual_group_all_b((DN_V), DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, q4_undef_f32()); \
    if (scatter_tok) {                                                                                  \
        const int _tj0 = swnt_tj[(TJ_OFF) + 0], _tj1 = swnt_tj[(TJ_OFF) + 1];                           \
        const int _tj2 = swnt_tj[(TJ_OFF) + 2], _tj3 = swnt_tj[(TJ_OFF) + 3];                           \
        cd[0] = (_tj0 >> 16) & 7; cd[1] = _tj0 & 0xffff; v_f32_st_tnsr_partial(cd, out_dn_sc, (DN_V), 0, 0); \
        cd[0] = (_tj1 >> 16) & 7; cd[1] = _tj1 & 0xffff; v_f32_st_tnsr_partial(cd, out_dn_sc, _d1,    0, 0); \
        cd[0] = (_tj2 >> 16) & 7; cd[1] = _tj2 & 0xffff; v_f32_st_tnsr_partial(cd, out_dn_sc, _d2,    0, 0); \
        cd[0] = (_tj3 >> 16) & 7; cd[1] = _tj3 & 0xffff; v_f32_st_tnsr_partial(cd, out_dn_sc, _d3,    0, 0); \
    } else {                                                                                            \
        float64 _dpk = v_f32_sel_eq_i32_b(lid_i, (int64)1, _d1, (DN_V));                                \
        _dpk = v_f32_sel_eq_i32_b(lid_i, (int64)2, _d2, _dpk);                                          \
        _dpk = v_f32_sel_eq_i32_b(lid_i, (int64)3, _d3, _dpk);                                          \
        cd[0] = (M_ROW); cd[1] = 0; v_f32_st_tnsr_partial(cd, out_dn_sc, _dpk, 3, 0);                   \
    }                                                                                                   \
} while (0)

#define SWNT_EMIT_ROW(CO, M_ROW, H0, H1, H2, H3, INV_B) do {                                            \
    const bfloat128 _b0 = v_bf16_mul_b((H0), (INV_B));                                                  \
    const bfloat128 _b1 = v_bf16_mul_b((H1), (INV_B));                                                  \
    const bfloat128 _b2 = v_bf16_mul_b((H2), (INV_B));                                                  \
    const bfloat128 _b3 = v_bf16_mul_b((H3), (INV_B));                                                  \
    minifloat256 _q0 = v_convert_bf16_to_f8_b(_b0, 0, SW_CLIP_FP, (minifloat256)0);                     \
    minifloat256 _q1 = v_convert_bf16_to_f8_b(_b2, 0, SW_CLIP_FP, (minifloat256)0);                     \
    _q0 = v_convert_bf16_to_f8_b(_b1, 1, SW_CLIP_FP, _q0);                                              \
    _q1 = v_convert_bf16_to_f8_b(_b3, 1, SW_CLIP_FP, _q1);                                              \
    (CO)[1] = (M_ROW);                                                                                  \
    (CO)[0] = 0;   v_f8_st_tnsr((CO), out_h_f8, _q0);                                                   \
    (CO)[0] = 256; v_f8_st_tnsr((CO), out_h_f8, _q1);                                                   \
} while (0)

#define SWNT_PROCESS_VALID_RUN(CUR_B, SM_GU, SM_DN, ROW_BASE, SUB_BASE, N_RUN) do {                     \
    const float64 _sm_dn_v = (float64)(SM_DN);                                                          \
    int _s = 0;                                                                                         \
    _Pragma("nounroll")                                                                                 \
    for (; _s + 8 <= (N_RUN); _s += 8) {                                                                \
        const int _m0 = (ROW_BASE) + _s;                                                                \
        const int _sb = 2 + (SUB_BASE) + _s;                                                            \
        const float _x0 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 0, 0, 0, 0, 0}, in_x_sc));\
        const float _x1 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 1, 0, 0, 0, 0}, in_x_sc));\
        const float _x2 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 2, 0, 0, 0, 0}, in_x_sc));\
        const float _x3 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 3, 0, 0, 0, 0}, in_x_sc));\
        const float _x4 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 4, 0, 0, 0, 0}, in_x_sc));\
        const float _x5 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 5, 0, 0, 0, 0}, in_x_sc));\
        const float _x6 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 6, 0, 0, 0, 0}, in_x_sc));\
        const float _x7 = s_f32_ld_g((__global__ float*)gen_addr((int5){_m0 + 7, 0, 0, 0, 0}, in_x_sc));\
        if (scatter_tok) {                                                                              \
            const int _j0 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 0, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j1 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 1, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j2 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 2, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j3 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 3, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j4 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 4, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j5 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 5, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j6 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 6, (CUR_B), 0, 0, 0}, bin_meta)); \
            const int _j7 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 7, (CUR_B), 0, 0, 0}, bin_meta)); \
            swnt_tj[0] = _j0; swnt_tj[1] = _j1; swnt_tj[2] = _j2; swnt_tj[3] = _j3;                     \
            swnt_tj[4] = _j4; swnt_tj[5] = _j5; swnt_tj[6] = _j6; swnt_tj[7] = _j7;                     \
        }                                                                                               \
        swnt_sc[0] = _x0 * (SM_GU); swnt_sc[1] = _x1 * (SM_GU);                                         \
        swnt_sc[2] = _x2 * (SM_GU); swnt_sc[3] = _x3 * (SM_GU);                                         \
        swnt_sc[4] = _x4 * (SM_GU); swnt_sc[5] = _x5 * (SM_GU);                                         \
        swnt_sc[6] = _x6 * (SM_GU); swnt_sc[7] = _x7 * (SM_GU);                                         \
        _Pragma("nounroll")                                                                             \
        for (int _qi = 0; _qi < 8; ++_qi) {                                                             \
            const bfloat128 _scb = (bfloat128)(bf16)swnt_sc[_qi];                                       \
            bfloat128 _rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3, _h0, _h1, _h2, _h3, _mx;          \
            SWNT_LOAD8_ROW(ci, _m0 + _qi, _rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3);              \
            SWNT_EVAL_ROW(_rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3, _scb, _h0, _h1, _h2, _h3, _mx); \
            const int _vb = _qi << 2;                                                                   \
            swnt_vlm[_vb + 0] = _h0; swnt_vlm[_vb + 1] = _h1;                                           \
            swnt_vlm[_vb + 2] = _h2; swnt_vlm[_vb + 3] = _h3;                                           \
            swnt_mx[_qi] = _mx;                                                                         \
        }                                                                                               \
        float64 _P0, _P1, _sc_v0, _sc_v1;                                                               \
        SWNT_PACK4_MAX(swnt_mx[0], swnt_mx[1], swnt_mx[2], swnt_mx[3], _P0);                            \
        SWNT_PACK4_MAX(swnt_mx[4], swnt_mx[5], swnt_mx[6], swnt_mx[7], _P1);                            \
        SWNT_PACK4_SC(swnt_sc[0], swnt_sc[1], swnt_sc[2], swnt_sc[3], _sc_v0);                          \
        SWNT_PACK4_SC(swnt_sc[4], swnt_sc[5], swnt_sc[6], swnt_sc[7], _sc_v1);                          \
        /* 2-way interleaved 16->1 reduction + 2-NR rcp on (P0, P1) for 8 rows at once! */              \
        const float64 _g0 = v_f32_mov_group_b(_P0, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());           \
        const float64 _g1 = v_f32_mov_group_b(_P1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());           \
        _P0 = v_f32_max_b(_P0, _g0); _P1 = v_f32_max_b(_P1, _g1);                                       \
        const float64 _s40 = v_f32_shuffle_b(_P0, c4, 0, q4_undef_f32());                               \
        const float64 _s41 = v_f32_shuffle_b(_P1, c4, 0, q4_undef_f32());                               \
        _P0 = v_f32_max_b(_P0, _s40); _P1 = v_f32_max_b(_P1, _s41);                                     \
        const float64 _s20 = v_f32_shuffle_b(_P0, c2, 0, q4_undef_f32());                               \
        const float64 _s21 = v_f32_shuffle_b(_P1, c2, 0, q4_undef_f32());                               \
        _P0 = v_f32_max_b(_P0, _s20); _P1 = v_f32_max_b(_P1, _s21);                                     \
        const float64 _s10 = v_f32_shuffle_b(_P0, c1, 0, q4_undef_f32());                               \
        const float64 _s11 = v_f32_shuffle_b(_P1, c1, 0, q4_undef_f32());                               \
        _P0 = v_f32_max_b(_P0, _s10); _P1 = v_f32_max_b(_P1, _s11);                                     \
        const float64 _hsc0 = (_P0 * _sc_v0 + 1e-8f) * (1.0f / 240.0f);                                 \
        const float64 _hsc1 = (_P1 * _sc_v1 + 1e-8f) * (1.0f / 240.0f);                                 \
        const float64 _dn0  = v_f32_sel_eq_f32_b(_sc_v0, 0.0f, 0.0f, _hsc0 * _sm_dn_v);                 \
        const float64 _dn1  = v_f32_sel_eq_f32_b(_sc_v1, 0.0f, 0.0f, _hsc1 * _sm_dn_v);                 \
        const float64 _nv0 = -_hsc0, _nv1 = -_hsc1;                                                     \
        float64 _e0 = as_float64((int64)0x7ef311c3 - as_int64(_hsc0));                                  \
        float64 _e1 = as_float64((int64)0x7ef311c3 - as_int64(_hsc1));                                  \
        float64 _r0 = v_f32_mac_b(_nv0, _e0, (float64)2.0f);                                            \
        float64 _r1 = v_f32_mac_b(_nv1, _e1, (float64)2.0f);                                            \
        _e0 = _e0 * _r0; _e1 = _e1 * _r1;                                                               \
        _r0 = v_f32_mac_b(_nv0, _e0, (float64)2.0f);                                                    \
        _r1 = v_f32_mac_b(_nv1, _e1, (float64)2.0f);                                                    \
        _e0 = _e0 * _r0; _e1 = _e1 * _r1;                                                               \
        const float64 _iv0 = _e0 * _sc_v0, _iv1 = _e1 * _sc_v1;                                         \
        SWNT_STORE4_DNSC(_dn0, 0, _m0 + 0);                                                             \
        SWNT_STORE4_DNSC(_dn1, 4, _m0 + 4);                                                             \
        const bfloat128 _ia0 = v_convert_f32_to_bf16_all_b((float64_pair_t){_iv0, _iv0});               \
        const bfloat128 _ia1 = v_convert_f32_to_bf16_all_b((float64_pair_t){_iv1, _iv1});               \
        swnt_inv[0] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[1] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[2] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[3] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[4] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[5] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[6] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, q4_undef_bf16()); \
        swnt_inv[7] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, q4_undef_bf16()); \
        /* 2-Row Interleaved Emit (8 vecs at once -> ZERO VPU NOPs!) */                                 \
        _Pragma("nounroll")                                                                             \
        for (int _qi = 0; _qi < 8; _qi += 2) {                                                          \
            const int _v0 = _qi << 2, _v1 = (_qi + 1) << 2;                                             \
            const bfloat128 _ib0 = swnt_inv[_qi + 0], _ib1 = swnt_inv[_qi + 1];                         \
            const bfloat128 _a0 = v_bf16_mul_b(swnt_vlm[_v0 + 0], _ib0);                                \
            const bfloat128 _a1 = v_bf16_mul_b(swnt_vlm[_v0 + 1], _ib0);                                \
            const bfloat128 _a2 = v_bf16_mul_b(swnt_vlm[_v0 + 2], _ib0);                                \
            const bfloat128 _a3 = v_bf16_mul_b(swnt_vlm[_v0 + 3], _ib0);                                \
            const bfloat128 _b0 = v_bf16_mul_b(swnt_vlm[_v1 + 0], _ib1);                                \
            const bfloat128 _b1 = v_bf16_mul_b(swnt_vlm[_v1 + 1], _ib1);                                \
            const bfloat128 _b2 = v_bf16_mul_b(swnt_vlm[_v1 + 2], _ib1);                                \
            const bfloat128 _b3 = v_bf16_mul_b(swnt_vlm[_v1 + 3], _ib1);                                \
            minifloat256 _q0 = v_convert_bf16_to_f8_b(_a0, 0, SW_CLIP_FP, (minifloat256)0);             \
            minifloat256 _q1 = v_convert_bf16_to_f8_b(_a2, 0, SW_CLIP_FP, (minifloat256)0);             \
            minifloat256 _q2 = v_convert_bf16_to_f8_b(_b0, 0, SW_CLIP_FP, (minifloat256)0);             \
            minifloat256 _q3 = v_convert_bf16_to_f8_b(_b2, 0, SW_CLIP_FP, (minifloat256)0);             \
            _q0 = v_convert_bf16_to_f8_b(_a1, 1, SW_CLIP_FP, _q0);                                      \
            _q1 = v_convert_bf16_to_f8_b(_a3, 1, SW_CLIP_FP, _q1);                                      \
            _q2 = v_convert_bf16_to_f8_b(_b1, 1, SW_CLIP_FP, _q2);                                      \
            _q3 = v_convert_bf16_to_f8_b(_b3, 1, SW_CLIP_FP, _q3);                                      \
            co[1] = _m0 + _qi + 0; co[0] = 0; v_f8_st_tnsr(co, out_h_f8, _q0);                          \
            co[0] = 256;                      v_f8_st_tnsr(co, out_h_f8, _q1);                          \
            co[1] = _m0 + _qi + 1; co[0] = 0; v_f8_st_tnsr(co, out_h_f8, _q2);                          \
            co[0] = 256;                      v_f8_st_tnsr(co, out_h_f8, _q3);                          \
        }                                                                                               \
    }                                                                                                   \
    _Pragma("nounroll")                                                                                 \
    for (; _s < (N_RUN); ++_s) {                                                                        \
        const int _mr = (ROW_BASE) + _s;                                                                \
        const float _xsc = s_f32_ld_g((__global__ float*)gen_addr((int5){_mr, 0, 0, 0, 0}, in_x_sc));   \
        if (_xsc == 0.0f) {                                                                             \
            if (!scatter_tok) {                                                                         \
                cd[0] = _mr; cd[1] = 0; v_f32_st_tnsr_partial(cd, out_dn_sc, zf32, 0, 0);               \
            }                                                                                           \
            co[1] = _mr; co[0] = 0; v_f8_st_tnsr(co, out_h_f8, zf8);                                    \
            co[0] = 256;            v_f8_st_tnsr(co, out_h_f8, zf8);                                    \
            continue;                                                                                   \
        }                                                                                               \
        const float _sc = _xsc * (SM_GU);                                                               \
        bfloat128 _rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3, _h0, _h1, _h2, _h3, _mx_bf;           \
        SWNT_LOAD8_ROW(ci, _mr, _rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3);                        \
        SWNT_EVAL_ROW(_rg0, _ru0, _rg1, _ru1, _rg2, _ru2, _rg3, _ru3, (bfloat128)(bf16)_sc, _h0, _h1, _h2, _h3, _mx_bf); \
        const float64_pair_t _mxf = v_convert_bf16_to_f32_all_b(_mx_bf);                                \
        const float64 _mx = fp8v2_max64(v_f32_max_b(_mxf.v1, _mxf.v2), c4, c2, c1);                     \
        const float64 _h_sc  = (_mx * (float64)_sc + 1e-8f) * (1.0f / 240.0f);                          \
        const float64 _dn_sc = _h_sc * _sm_dn_v;                                                        \
        const float64 _inv_h = dm_rcp_2nr(_h_sc) * (float64)_sc;                                        \
        if (scatter_tok) {                                                                              \
            const int _tj = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + (SUB_BASE) + _s, (CUR_B), 0, 0, 0}, bin_meta)); \
            cd[0] = (_tj >> 16) & 7; cd[1] = _tj & 0xffff; v_f32_st_tnsr_partial(cd, out_dn_sc, _dn_sc, 0, 0); \
        } else {                                                                                        \
            cd[0] = _mr; cd[1] = 0; v_f32_st_tnsr_partial(cd, out_dn_sc, _dn_sc, 0, 0);                 \
        }                                                                                               \
        const bfloat128 _inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){_inv_h, _inv_h});         \
        SWNT_EMIT_ROW(co, _mr, _h0, _h1, _h2, _h3, _inv_b);                                             \
    }                                                                                                   \
} while (0)

void main(tensor in_gu,      // 0: [1024, rows] BF16 (interleaved [g0,u0,g1,u1,g2,u2,g3,u3])
          tensor in_x_sc,    // 1: [rows] F32
          tensor bin_meta,   // 2: [2 + cap, max_bins] I32 (when flags&1: entry = (j<<16)|tok!)
          tensor w13_smax,   // 3: [256] F32 (HBM)
          tensor w2_smax,    // 4: [256] F32 (HBM)
          tensor out_h_f8,   // 5: [512, rows] FP8_143 (K-permuted matching deq_f8_nt mode=0!)
          tensor out_dn_sc,  // 6: [rows] F32 (flags==0) OR [8, R] F32 contiguous-by-tok (flags&1)!
          int b0, int cap, int rows, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int m_beg  = start[1];
    const int m_end  = (end[1] < rows) ? end[1] : rows;
    if (m_beg >= m_end || cap <= 0) return;
    cache_invalidate(SW_D);

    const int scatter_tok = flags & 1;
    const uint64 lid_u = read_lane_id_4b_b();
    const int64  lid_i = (int64)lid_u;
    const uint64 l8    = lid_u & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((const uchar256*)&c4u);
    const uchar256 c2  = *((const uchar256*)&c2u);
    const uchar256 c1  = *((const uchar256*)&c1u);
    const minifloat256 zf8 = (minifloat256)0;
    const float64 zf32 = (float64)0.0f;

    bfloat128 tc0, tc1;
    Q4_BF16_SIG6_INIT(tc0, tc1);
    const bfloat128 k272 = (bf16)272.0f;

    int5 ci = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    int5 cd = {0, 0, 0, 0, 0};

    // Build disjoint valid-row segments (24-TPC exact balanced split when eligible, else contiguous fallback)
    // and zero padded rows first -> ONE single copy of SWNT_PROCESS_VALID_RUN (compact <16 KiB .text)!
    int n_seg = 0;
    const int K_bins = rows / cap;
    const int tid    = (rows >= 24) ? ((24 * m_beg + 23) / rows) : -1;
    const int is_bal24 = (K_bins >= 1 && K_bins <= 16 && K_bins * cap == rows && tid >= 0 && tid < 24
                          && ((tid * rows) / 24 == m_beg) && (((tid + 1) * rows) / 24 == m_end));
    if (is_bal24) {
        int tot_val = 0, tot_pad = 0;
#pragma loop_unroll(1)
        for (int bk = 0; bk < K_bins; ++bk) {
            int c = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b0 + bk, 0, 0, 0}, bin_meta));
            if (c < 0) c = 0;
            if (c > cap) c = cap;
            swnt_bcnt[bk] = c;
            tot_val += c;
            tot_pad += (cap - c);
        }
        const int n_oct = tot_val >> 3;
        const int rem_v = tot_val & 7;
        const int v_beg = (tot_val >= 192)
            ? ((tid == 0) ? 0 : (rem_v + (((tid * n_oct) / 24) << 3)))
            : ((tid * tot_val) / 24);
        const int v_end = (tot_val >= 192)
            ? ((tid == 23) ? tot_val : (rem_v + ((((tid + 1) * n_oct) / 24) << 3)))
            : (((tid + 1) * tot_val) / 24);
        if (v_beg < v_end) {
            int v_off = 0;
#pragma loop_unroll(1)
            for (int bk = 0; bk < K_bins; ++bk) {
                const int cnt = swnt_bcnt[bk];
                const int lo  = (v_beg > v_off) ? (v_beg - v_off) : 0;
                const int hi  = (v_end < v_off + cnt) ? (v_end - v_off) : cnt;
                v_off += cnt;
                if (lo < hi) {
                    swnt_seg_cb[n_seg]  = b0 + bk;
                    swnt_seg_rb[n_seg]  = bk * cap + lo;
                    swnt_seg_lo[n_seg]  = lo;
                    swnt_seg_len[n_seg] = hi - lo;
                    ++n_seg;
                }
            }
        }
        const int p_beg = (tid * tot_pad) / 24;
        const int p_end = ((tid + 1) * tot_pad) / 24;
        if (p_beg < p_end) {
            int p_off = 0;
#pragma loop_unroll(1)
            for (int bk = 0; bk < K_bins; ++bk) {
                const int cnt = swnt_bcnt[bk];
                const int pad = cap - cnt;
                const int lo  = (p_beg > p_off) ? (p_beg - p_off) : 0;
                const int hi  = (p_end < p_off + pad) ? (p_end - p_off) : pad;
                p_off += pad;
                if (lo < hi) {
                    const int rbase = bk * cap + cnt + lo;
                    const int n_p   = hi - lo;
#pragma loop_unroll(1)
                    for (int p = 0; p < n_p; ++p) {
                        const int pm = rbase + p;
                        if (!scatter_tok) {
                            cd[0] = pm; cd[1] = 0; v_f32_st_tnsr_partial(cd, out_dn_sc, zf32, 0, 0);
                        }
                        co[1] = pm; co[0] = 0; v_f8_st_tnsr(co, out_h_f8, zf8);
                        co[0] = 256;           v_f8_st_tnsr(co, out_h_f8, zf8);
                    }
                }
            }
        }
    } else {
        int k = 0, sub = m_beg;
        if ((cap & (cap - 1)) == 0) {
            int sh = 0, tmp = cap;
            while (tmp > 1) { tmp >>= 1; ++sh; }
            k   = m_beg >> sh;
            sub = m_beg & (cap - 1);
        } else {
#pragma loop_unroll(1)
            for (; sub >= cap; sub -= cap) ++k;
        }
        int cached_k = -1, cur_b = 0, cur_cnt = 0;
#pragma loop_unroll(1)
        for (int m = m_beg; m < m_end; ) {
            if (k != cached_k) {
                cached_k = k;
                cur_b   = b0 + k;
                cur_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
                if (cur_cnt < 0) cur_cnt = 0;
                if (cur_cnt > cap) cur_cnt = cap;
            }
            if (sub >= cur_cnt) {
                const int rem_bin = cap - sub;
                const int rem_it  = m_end - m;
                const int n_pad   = (rem_bin < rem_it) ? rem_bin : rem_it;
#pragma loop_unroll(1)
                for (int p = 0; p < n_pad; ++p) {
                    const int pm = m + p;
                    if (!scatter_tok) {
                        cd[0] = pm; cd[1] = 0; v_f32_st_tnsr_partial(cd, out_dn_sc, zf32, 0, 0);
                    }
                    co[1] = pm; co[0] = 0; v_f8_st_tnsr(co, out_h_f8, zf8);
                    co[0] = 256;           v_f8_st_tnsr(co, out_h_f8, zf8);
                }
                m += n_pad; sub += n_pad;
                if (sub >= cap) { sub -= cap; ++k; }
                continue;
            }
            const int rem_val = cur_cnt - sub;
            const int rem_it  = m_end - m;
            const int n_run   = (rem_val < rem_it) ? rem_val : rem_it;
            if (n_seg < 32) {
                swnt_seg_cb[n_seg]  = cur_b;
                swnt_seg_rb[n_seg]  = m;
                swnt_seg_lo[n_seg]  = sub;
                swnt_seg_len[n_seg] = n_run;
                ++n_seg;
            }
            m += n_run; sub += n_run;
            if (sub >= cap) { sub -= cap; ++k; }
        }
    }

#pragma loop_unroll(1)
    for (int si = 0; si < n_seg; ++si) {
        const int cur_b = swnt_seg_cb[si];
        const int rbase = swnt_seg_rb[si];
        const int sub0  = swnt_seg_lo[si];
        const int n_run = swnt_seg_len[si];
        const int eid   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, bin_meta)) & 255;
        const float sm_gu = s_f32_ld_g((__global__ float*)gen_addr((int5){eid, 0, 0, 0, 0}, w13_smax));
        const float sm_dn = s_f32_ld_g((__global__ float*)gen_addr((int5){eid, 0, 0, 0, 0}, w2_smax));
        SWNT_PROCESS_VALID_RUN(cur_b, sm_gu, sm_dn, rbase, sub0, n_run);
    }
}
#endif

// =================================================================================================
// KERNEL 5: qwen4_fp8_row_quant — Dynamic Per-Row BF16 [K, R] -> fp8_143 [K, R] + F32 x_sc[R]
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 5)

__local__ bfloat128 rq_vlm[32];  // up to K=4096 (32 x 128 BF16 = 8 KiB VLM)

void main(tensor in_x,    // 0: [K, R] BF16
          tensor out_f8,  // 1: [K, R] FP8_143
          tensor out_sc,  // 2: [R] F32
          int K, int R) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_end  = (end[1] < R) ? end[1] : R;
    if (start[1] >= r_end || K <= 0 || K > 4096) return;
    cache_invalidate(SW_D);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);
    const int nv = K >> 7;  // 16 (K=2048), 32 (K=4096), 4 (K=512)
    const int np = K >> 8;

#pragma loop_unroll(1)
    for (int r = start[1]; r < r_end; ++r) {
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
#pragma loop_unroll(1)
        for (int v = 0; v < nv; v += 2) {
            const bfloat128 a = v_bf16_ld_tnsr_b((int5){(v + 0) << 7, r, 0, 0, 0}, in_x, SW_L0CS);
            const bfloat128 b = v_bf16_ld_tnsr_b((int5){(v + 1) << 7, r, 0, 0, 0}, in_x, SW_L0CS);
            rq_vlm[v + 0] = a;
            rq_vlm[v + 1] = b;
            mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
            mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = fp8v2_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
        const float64 inv_v = dm_rcp(sc_v);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_sc, sc_v, 0, 0);
#pragma loop_unroll(1)
        for (int p = 0; p < np; ++p) {
            const bfloat128 sa = rq_vlm[p * 2 + 0] * inv_b;
            const bfloat128 sb = rq_vlm[p * 2 + 1] * inv_b;
            v_f8_st_tnsr((int5){p << 8, r, 0, 0, 0}, out_f8, fp8v2_pack_pair256(sa, sb));
        }
    }
}
#endif

// =================================================================================================
// KERNEL 6: qwen4_fp8_col_rescale — 24-TPC Flat 2-Deep SWP Per-Row x Per-Channel BF16 Rescale!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 6)

#define Q4CR_EMIT(YB, W0, W1, COL, ROW, XSC) do {                                                    \
    const float128 _yv  = v_convert_bf16_to_f32_all_b((YB));                                         \
    const float128 _res = v_f32_mul_x2_b(_yv, (W0) * (XSC), (W1) * (XSC));                           \
    v_bf16_st_tnsr((int5){(COL), (ROW), 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(_res));         \
} while (0)

void main(tensor in_y,   // 0: [N, R] BF16 (may alias out_y!)
          tensor in_xsc, // 1: [R] F32
          tensor in_ws,  // 2: [N] F32 (pre-interleaved per 128-col block!)
          tensor out_y,  // 3: [N, R] BF16
          int N, int R) {
    const int row_mode = (R >> 30) & 1;
    R &= 0x3fffffff;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int nc     = N >> 7;
    if (nc <= 0 || R <= 0) return;
    cache_invalidate(SW_D);

    if (row_mode) {
        const int r0 = start[1];
        const int r1 = (end[1] < R) ? end[1] : R;
        if (r0 >= r1) return;
        float64 xsc  = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r0, 0, 0, 0, 0}, in_xsc));
        bfloat128 yb = v_bf16_ld_tnsr_b((int5){0, r0, 0, 0, 0}, in_y, SW_L0CS);
        float64 w0   = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in_ws, SW_L0CS);
        float64 w1   = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in_ws, SW_L0CS);
        int r_cur = r0, c_cur = 0;
        const int total_it = (r1 - r0) * nc;
#pragma loop_unroll(1)
        for (int it = 0; it < total_it - 1; ++it) {
            int nc_next = c_cur + 128;
            int nr      = r_cur;
            if (nc_next >= N) {
                nc_next = 0;
                nr      = r_cur + 1;
            }
            const bfloat128 nyb = v_bf16_ld_tnsr_b((int5){nc_next, nr, 0, 0, 0}, in_y, SW_L0CS);
            const float64 nw0   = v_f32_ld_tnsr_b((int5){nc_next + 0,  0, 0, 0, 0}, in_ws, SW_L0CS);
            const float64 nw1   = v_f32_ld_tnsr_b((int5){nc_next + 64, 0, 0, 0, 0}, in_ws, SW_L0CS);
            Q4CR_EMIT(yb, w0, w1, c_cur, r_cur, xsc);
            if (nr != r_cur) {
                xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){nr, 0, 0, 0, 0}, in_xsc));
            }
            yb = nyb; w0 = nw0; w1 = nw1;
            r_cur = nr; c_cur = nc_next;
        }
        Q4CR_EMIT(yb, w0, w1, c_cur, r_cur, xsc);
        return;
    }

    const int total  = R * nc;
    const int i0     = start[1];
    const int i1     = (end[1] < total) ? end[1] : total;
    if (i0 >= i1) return;

    int r_cur = 0, rem = i0;
    if ((nc & (nc - 1)) == 0) {
        int sh = 0, tmp = nc;
        while (tmp > 1) { tmp >>= 1; ++sh; }
        r_cur = i0 >> sh;
        rem   = i0 & (nc - 1);
    } else {
        for (int b = 15; b >= 0; --b) {
            const int d = nc << b;
            if (d > 0 && rem >= d) {
                rem   -= d;
                r_cur |= (1 << b);
            }
        }
    }
    int c_cur = rem << 7;

    float64 xsc  = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r_cur, 0, 0, 0, 0}, in_xsc));
    bfloat128 yb = v_bf16_ld_tnsr_b((int5){c_cur, r_cur, 0, 0, 0}, in_y, SW_L0CS);
    float64 w0   = v_f32_ld_tnsr_b((int5){c_cur + 0,  0, 0, 0, 0}, in_ws, SW_L0CS);
    float64 w1   = v_f32_ld_tnsr_b((int5){c_cur + 64, 0, 0, 0, 0}, in_ws, SW_L0CS);

#pragma loop_unroll(1)
    for (int idx = i0; idx < i1 - 1; ++idx) {
        int nc_next = c_cur + 128;
        int nr      = r_cur;
        if (nc_next >= N) {
            nc_next = 0;
            nr      = r_cur + 1;
        }
        const bfloat128 nyb = v_bf16_ld_tnsr_b((int5){nc_next, nr, 0, 0, 0}, in_y, SW_L0CS);
        const float64 nw0   = v_f32_ld_tnsr_b((int5){nc_next + 0,  0, 0, 0, 0}, in_ws, SW_L0CS);
        const float64 nw1   = v_f32_ld_tnsr_b((int5){nc_next + 64, 0, 0, 0, 0}, in_ws, SW_L0CS);
        Q4CR_EMIT(yb, w0, w1, c_cur, r_cur, xsc);
        if (nr != r_cur) {
            xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){nr, 0, 0, 0, 0}, in_xsc));
        }
        yb = nyb; w0 = nw0; w1 = nw1;
        r_cur = nr; c_cur = nc_next;
    }
    Q4CR_EMIT(yb, w0, w1, c_cur, r_cur, xsc);
}
#endif

// =================================================================================================
// KERNEL 7: qwen4_fp8_mega_fin — Warroom-W2 Exact c+=1024 0-Spill 2 KiB DRAM-Row Mega-Prefill Finalize!
//   - c += 1024 (16 VRF accum + 8 VRF 2 KiB burst + 2 VRF scales = 26 VRF <= 40 VRF -> ZERO VLM spills!)
//   - 1-row-at-a-time 2 KiB contiguous DRAM bursts match bf16_mb_fin's silicon 1,422 GB/s!
//   - Parallel 17-scalar metadata burst + parallel 8-scalar in_dn_sc (SRAM!) burst -> 0 scalar spills!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 7)

__local__ bfloat128 mf_gw_bf16[16];

static inline float64 mf_sigmoid_s(float64 z) {
    const float64 cl = v_f32_min_b(v_f32_max_b(z, -87.0f), 87.0f);
    const float64 t  = cl * (-1.4426950408889634f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = v_f32_mac_b(0.0013333558f, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 d = v_f32_mac_b(p, as_float64((n + 127) << 23), 1.0f);
    return dm_rcp(d);
}

void main(tensor in_dn_all,  // 0: [2048, max_rows] BF16 (HBM)
          tensor in_dn_sc,   // 1: [max_rows] F32 (SRAM s_mega_dn_sc or HBM fallback)
          tensor in_x,       // 2: [2048, R] BF16 (HBM)
          tensor in_sh_gate, // 3: [2048] BF16 (HBM) or precomputed [R] F32 when flags & 1
          tensor in_tslots,  // 4: [8, R] I32 (HBM)
          tensor in_tw,      // 5: [8, R] F32 (HBM)
          tensor in_sh_dn,   // 6: [2048, R] BF16 (HBM)
          tensor out_y,      // 7: [2048, R] BF16 (HBM)
          int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_end  = (end[1] < R) ? end[1] : R;
    if (start[1] >= r_end) return;
    cache_invalidate(SW_D);

    const int precomp_sh = flags & 1;
    if (!precomp_sh) {
#pragma loop_unroll(1)
        for (int i = 0; i < 16; ++i) {
            mf_gw_bf16[i] = v_bf16_ld_tnsr_b((int5){i << 7, 0, 0, 0, 0}, in_sh_gate);
        }
    }

#pragma loop_unroll(1)
    for (int r = start[1]; r < r_end; ++r) {
        const float sg_pre = precomp_sh ? s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_sh_gate)) : 0.0f;
        const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in_tslots));
        const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in_tslots));
        const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, in_tslots));
        const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, in_tslots));
        const int s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){4, r, 0, 0, 0}, in_tslots));
        const int s5 = s_i32_ld_g((__global__ int*)gen_addr((int5){5, r, 0, 0, 0}, in_tslots));
        const int s6 = s_i32_ld_g((__global__ int*)gen_addr((int5){6, r, 0, 0, 0}, in_tslots));
        const int s7 = s_i32_ld_g((__global__ int*)gen_addr((int5){7, r, 0, 0, 0}, in_tslots));
        const float t0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in_tw));
        const float t1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, in_tw));
        const float t2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, in_tw));
        const float t3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, in_tw));
        const float t4 = s_f32_ld_g((__global__ float*)gen_addr((int5){4, r, 0, 0, 0}, in_tw));
        const float t5 = s_f32_ld_g((__global__ float*)gen_addr((int5){5, r, 0, 0, 0}, in_tw));
        const float t6 = s_f32_ld_g((__global__ float*)gen_addr((int5){6, r, 0, 0, 0}, in_tw));
        const float t7 = s_f32_ld_g((__global__ float*)gen_addr((int5){7, r, 0, 0, 0}, in_tw));

        const int skip_dn_sc  = (flags >> 3) & 1;
        const int contig_dnsc = (flags >> 5) & 1;
        float d0 = 1.0f, d1 = 1.0f, d2 = 1.0f, d3 = 1.0f, d4 = 1.0f, d5 = 1.0f, d6 = 1.0f, d7 = 1.0f;
        if (!skip_dn_sc) {
            if (contig_dnsc) {
                // Contiguous [8, R] per-token dn_sc (1 single cacheline! ZERO random lookup, ZERO s0..s7 dep!)
                d0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in_dn_sc));
                d1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, in_dn_sc));
                d2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, in_dn_sc));
                d3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, in_dn_sc));
                d4 = s_f32_ld_g((__global__ float*)gen_addr((int5){4, r, 0, 0, 0}, in_dn_sc));
                d5 = s_f32_ld_g((__global__ float*)gen_addr((int5){5, r, 0, 0, 0}, in_dn_sc));
                d6 = s_f32_ld_g((__global__ float*)gen_addr((int5){6, r, 0, 0, 0}, in_dn_sc));
                d7 = s_f32_ld_g((__global__ float*)gen_addr((int5){7, r, 0, 0, 0}, in_dn_sc));
            } else {
                d0 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s0 >= 0) ? s0 : 0, 0, 0, 0, 0}, in_dn_sc));
                d1 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s1 >= 0) ? s1 : 0, 0, 0, 0, 0}, in_dn_sc));
                d2 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s2 >= 0) ? s2 : 0, 0, 0, 0, 0}, in_dn_sc));
                d3 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s3 >= 0) ? s3 : 0, 0, 0, 0, 0}, in_dn_sc));
                d4 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s4 >= 0) ? s4 : 0, 0, 0, 0, 0}, in_dn_sc));
                d5 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s5 >= 0) ? s5 : 0, 0, 0, 0, 0}, in_dn_sc));
                d6 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s6 >= 0) ? s6 : 0, 0, 0, 0, 0}, in_dn_sc));
                d7 = s_f32_ld_g((__global__ float*)gen_addr((int5){(s7 >= 0) ? s7 : 0, 0, 0, 0, 0}, in_dn_sc));
            }
        }

        int sl[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
        float ws[8] = {t0 * d0, t1 * d1, t2 * d2, t3 * d3, t4 * d4, t5 * d5, t6 * d6, t7 * d7};

        bfloat128 sg_bf;
        if (precomp_sh) {
            sg_bf = (bfloat128)(bf16)sg_pre;
        } else {
            float128 dot = {0.0f, 0.0f};
#pragma loop_unroll(1)
            for (int i = 0; i < 16; ++i) {
                const bfloat128 xv = v_bf16_ld_tnsr_b((int5){i << 7, r, 0, 0, 0}, in_x, SW_L0CS);
                dot = v_bf16_mac_acc32_b(xv, mf_gw_bf16[i], dot, 0);
            }
            const float64 sh_sig = mf_sigmoid_s(dm_row_sum(dot.v1 + dot.v2));
            sg_bf = v_convert_f32_to_bf16_all_b((float128){sh_sig, sh_sig});
        }

        const int sched_mode = (flags >> 1) & 3;
        const int all_ok = ((s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7) >= 0);

        if (sched_mode == 1 && all_ok) {
            // ALL-9-ROWS-IN-FLIGHT c += 256 (18 parallel HBM loads = 4.5 KiB across 9 DRAM banks, 22 VRF -> 0 spills!)
            const bf16 w0 = (bf16)ws[0], w1 = (bf16)ws[1], w2 = (bf16)ws[2], w3 = (bf16)ws[3];
            const bf16 w4 = (bf16)ws[4], w5 = (bf16)ws[5], w6 = (bf16)ws[6], w7 = (bf16)ws[7];
#pragma loop_unroll(1)
            for (int c = 0; c < 2048; c += 256) {
                const bfloat128 sd0 = v_bf16_ld_tnsr_b((int5){c,       r,  0, 0, 0}, in_sh_dn,  SW_L0CS);
                const bfloat128 sd1 = v_bf16_ld_tnsr_b((int5){c + 128, r,  0, 0, 0}, in_sh_dn,  SW_L0CS);
                const bfloat128 e00 = v_bf16_ld_tnsr_b((int5){c,       s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e01 = v_bf16_ld_tnsr_b((int5){c + 128, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e10 = v_bf16_ld_tnsr_b((int5){c,       s1, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e11 = v_bf16_ld_tnsr_b((int5){c + 128, s1, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e20 = v_bf16_ld_tnsr_b((int5){c,       s2, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e21 = v_bf16_ld_tnsr_b((int5){c + 128, s2, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e30 = v_bf16_ld_tnsr_b((int5){c,       s3, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e31 = v_bf16_ld_tnsr_b((int5){c + 128, s3, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e40 = v_bf16_ld_tnsr_b((int5){c,       s4, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e41 = v_bf16_ld_tnsr_b((int5){c + 128, s4, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e50 = v_bf16_ld_tnsr_b((int5){c,       s5, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e51 = v_bf16_ld_tnsr_b((int5){c + 128, s5, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e60 = v_bf16_ld_tnsr_b((int5){c,       s6, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e61 = v_bf16_ld_tnsr_b((int5){c + 128, s6, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e70 = v_bf16_ld_tnsr_b((int5){c,       s7, 0, 0, 0}, in_dn_all, SW_L0CS);
                const bfloat128 e71 = v_bf16_ld_tnsr_b((int5){c + 128, s7, 0, 0, 0}, in_dn_all, SW_L0CS);
                float128 a0 = v_bf16_mul_acc32_b(sd0, sg_bf, 0);
                float128 a1 = v_bf16_mul_acc32_b(sd1, sg_bf, 0);
                a0 = v_bf16_mac_acc32_b(e00, w0, a0, 0); a1 = v_bf16_mac_acc32_b(e01, w0, a1, 0);
                a0 = v_bf16_mac_acc32_b(e10, w1, a0, 0); a1 = v_bf16_mac_acc32_b(e11, w1, a1, 0);
                a0 = v_bf16_mac_acc32_b(e20, w2, a0, 0); a1 = v_bf16_mac_acc32_b(e21, w2, a1, 0);
                a0 = v_bf16_mac_acc32_b(e30, w3, a0, 0); a1 = v_bf16_mac_acc32_b(e31, w3, a1, 0);
                a0 = v_bf16_mac_acc32_b(e40, w4, a0, 0); a1 = v_bf16_mac_acc32_b(e41, w4, a1, 0);
                a0 = v_bf16_mac_acc32_b(e50, w5, a0, 0); a1 = v_bf16_mac_acc32_b(e51, w5, a1, 0);
                a0 = v_bf16_mac_acc32_b(e60, w6, a0, 0); a1 = v_bf16_mac_acc32_b(e61, w6, a1, 0);
                a0 = v_bf16_mac_acc32_b(e70, w7, a0, 0); a1 = v_bf16_mac_acc32_b(e71, w7, a1, 0);
                v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a0));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a1));
            }
        } else if (sched_mode == 2 && all_ok) {
            // 2-ROW PIPELINED c += 1024 (16 loads = 4 KiB = TWO 2 KiB DRAM rows in flight simultaneously!)
#pragma loop_unroll(1)
            for (int c = 0; c < 2048; c += 1024) {
                bfloat128 p0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p4 = v_bf16_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p5 = v_bf16_ld_tnsr_b((int5){c + 640, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p6 = v_bf16_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                bfloat128 p7 = v_bf16_ld_tnsr_b((int5){c + 896, r, 0, 0, 0}, in_sh_dn, SW_L0CS);

                bfloat128 q0 = v_bf16_ld_tnsr_b((int5){c +   0, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q1 = v_bf16_ld_tnsr_b((int5){c + 128, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q2 = v_bf16_ld_tnsr_b((int5){c + 256, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q3 = v_bf16_ld_tnsr_b((int5){c + 384, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q4 = v_bf16_ld_tnsr_b((int5){c + 512, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q5 = v_bf16_ld_tnsr_b((int5){c + 640, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q6 = v_bf16_ld_tnsr_b((int5){c + 768, s0, 0, 0, 0}, in_dn_all, SW_L0CS);
                bfloat128 q7 = v_bf16_ld_tnsr_b((int5){c + 896, s0, 0, 0, 0}, in_dn_all, SW_L0CS);

                float128 a0 = v_bf16_mul_acc32_b(p0, sg_bf, 0);
                float128 a1 = v_bf16_mul_acc32_b(p1, sg_bf, 0);
                float128 a2 = v_bf16_mul_acc32_b(p2, sg_bf, 0);
                float128 a3 = v_bf16_mul_acc32_b(p3, sg_bf, 0);
                float128 a4 = v_bf16_mul_acc32_b(p4, sg_bf, 0);
                float128 a5 = v_bf16_mul_acc32_b(p5, sg_bf, 0);
                float128 a6 = v_bf16_mul_acc32_b(p6, sg_bf, 0);
                float128 a7 = v_bf16_mul_acc32_b(p7, sg_bf, 0);

#pragma loop_unroll(1)
                for (int h = 0; h < 7; ++h) {
                    const int fn = sl[h + 1];
                    p0 = v_bf16_ld_tnsr_b((int5){c +   0, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p1 = v_bf16_ld_tnsr_b((int5){c + 128, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p2 = v_bf16_ld_tnsr_b((int5){c + 256, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p3 = v_bf16_ld_tnsr_b((int5){c + 384, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p4 = v_bf16_ld_tnsr_b((int5){c + 512, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p5 = v_bf16_ld_tnsr_b((int5){c + 640, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p6 = v_bf16_ld_tnsr_b((int5){c + 768, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    p7 = v_bf16_ld_tnsr_b((int5){c + 896, fn, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bf16 wh = (bf16)ws[h];
                    a0 = v_bf16_mac_acc32_b(q0, wh, a0, 0); a1 = v_bf16_mac_acc32_b(q1, wh, a1, 0);
                    a2 = v_bf16_mac_acc32_b(q2, wh, a2, 0); a3 = v_bf16_mac_acc32_b(q3, wh, a3, 0);
                    a4 = v_bf16_mac_acc32_b(q4, wh, a4, 0); a5 = v_bf16_mac_acc32_b(q5, wh, a5, 0);
                    a6 = v_bf16_mac_acc32_b(q6, wh, a6, 0); a7 = v_bf16_mac_acc32_b(q7, wh, a7, 0);
                    q0 = p0; q1 = p1; q2 = p2; q3 = p3; q4 = p4; q5 = p5; q6 = p6; q7 = p7;
                }
                const bf16 w7 = (bf16)ws[7];
                a0 = v_bf16_mac_acc32_b(q0, w7, a0, 0); a1 = v_bf16_mac_acc32_b(q1, w7, a1, 0);
                a2 = v_bf16_mac_acc32_b(q2, w7, a2, 0); a3 = v_bf16_mac_acc32_b(q3, w7, a3, 0);
                a4 = v_bf16_mac_acc32_b(q4, w7, a4, 0); a5 = v_bf16_mac_acc32_b(q5, w7, a5, 0);
                a6 = v_bf16_mac_acc32_b(q6, w7, a6, 0); a7 = v_bf16_mac_acc32_b(q7, w7, a7, 0);
                v_bf16_st_tnsr((int5){c +   0, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a0));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a1));
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a2));
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a3));
                v_bf16_st_tnsr((int5){c + 512, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a4));
                v_bf16_st_tnsr((int5){c + 640, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a5));
                v_bf16_st_tnsr((int5){c + 768, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a6));
                v_bf16_st_tnsr((int5){c + 896, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a7));
            }
        } else {
#pragma loop_unroll(1)
            for (int c = 0; c < 2048; c += 1024) {
                const bfloat128 b0_s = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b1_s = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b2_s = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b3_s = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b4_s = v_bf16_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b5_s = v_bf16_ld_tnsr_b((int5){c + 640, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b6_s = v_bf16_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                const bfloat128 b7_s = v_bf16_ld_tnsr_b((int5){c + 896, r, 0, 0, 0}, in_sh_dn, SW_L0CS);
                float128 a0 = v_bf16_mul_acc32_b(b0_s, sg_bf, 0);
                float128 a1 = v_bf16_mul_acc32_b(b1_s, sg_bf, 0);
                float128 a2 = v_bf16_mul_acc32_b(b2_s, sg_bf, 0);
                float128 a3 = v_bf16_mul_acc32_b(b3_s, sg_bf, 0);
                float128 a4 = v_bf16_mul_acc32_b(b4_s, sg_bf, 0);
                float128 a5 = v_bf16_mul_acc32_b(b5_s, sg_bf, 0);
                float128 a6 = v_bf16_mul_acc32_b(b6_s, sg_bf, 0);
                float128 a7 = v_bf16_mul_acc32_b(b7_s, sg_bf, 0);
#pragma loop_unroll(1)
                for (int h = 0; h < 8; ++h) {
                    const int fi = sl[h];
                    if (fi < 0) continue;
                    const bfloat128 wv = (bf16)ws[h];
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c +   0, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){c + 512, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){c + 640, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){c + 768, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){c + 896, fi, 0, 0, 0}, in_dn_all, SW_L0CS);
                    a0 = v_bf16_mac_acc32_b(b0, wv, a0, 0);
                    a1 = v_bf16_mac_acc32_b(b1, wv, a1, 0);
                    a2 = v_bf16_mac_acc32_b(b2, wv, a2, 0);
                    a3 = v_bf16_mac_acc32_b(b3, wv, a3, 0);
                    a4 = v_bf16_mac_acc32_b(b4, wv, a4, 0);
                    a5 = v_bf16_mac_acc32_b(b5, wv, a5, 0);
                    a6 = v_bf16_mac_acc32_b(b6, wv, a6, 0);
                    a7 = v_bf16_mac_acc32_b(b7, wv, a7, 0);
                }
                v_bf16_st_tnsr((int5){c +   0, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a0));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a1));
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a2));
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a3));
                v_bf16_st_tnsr((int5){c + 512, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a4));
                v_bf16_st_tnsr((int5){c + 640, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a5));
                v_bf16_st_tnsr((int5){c + 768, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a6));
                v_bf16_st_tnsr((int5){c + 896, r, 0, 0, 0}, out_y, v_convert_f32_to_bf16_all_b(a7));
            }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 8: qwen4_fp8_sh_swiglu_quant — Fused Shared-Expert Rescale + SwiGLU + Per-Row FP8 Quant!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 8)

__local__ float64 sh_ws_vlm[16];  // 4 KiB VLM: 1024 F32 pre-interleaved scales (8 gate + 8 up)

void main(tensor in_gu,    // 0: [1024, R] BF16 (SRAM: gate[0..511], up[512..1023])
          tensor in_xsc,   // 1: [R] F32 (SRAM)
          tensor in_ws,    // 2: [1024] F32 (HBM, pre-interleaved per 128-col block)
          tensor out_hf8,  // 3: [512, R] FP8_143 (SRAM)
          tensor out_hsc,  // 4: [R] F32 (SRAM)
          int R) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_end  = (end[1] < R) ? end[1] : R;
    if (start[1] >= r_end) return;
    cache_invalidate(SW_D);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    // Hoist all 16 per-channel scale vectors once per TPC (zero HBM reads inside row loop!)
#pragma loop_unroll(1)
    for (int i = 0; i < 16; ++i) {
        sh_ws_vlm[i] = v_f32_ld_tnsr_b((int5){i << 6, 0, 0, 0, 0}, in_ws, SW_L0CS);
    }

#pragma loop_unroll(1)
    for (int r = start[1]; r < r_end; ++r) {
        const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));

        const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 gb2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 gb3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 ub0 = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 ub1 = v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 ub2 = v_bf16_ld_tnsr_b((int5){768, r, 0, 0, 0}, in_gu, SW_L0CS);
        const bfloat128 ub3 = v_bf16_ld_tnsr_b((int5){896, r, 0, 0, 0}, in_gu, SW_L0CS);

        const float128 g0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb0), sh_ws_vlm[0]  * xsc, sh_ws_vlm[1]  * xsc);
        const float128 u0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub0), sh_ws_vlm[8]  * xsc, sh_ws_vlm[9]  * xsc);
        const float128 s0 = fp8v2_sigmoid_x2(g0);
        const float128 h0 = v_f32_mul_x2_b(v_f32_mul_x2_b(g0, s0.v1, s0.v2), u0.v1, u0.v2);

        const float128 g1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb1), sh_ws_vlm[2]  * xsc, sh_ws_vlm[3]  * xsc);
        const float128 u1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub1), sh_ws_vlm[10] * xsc, sh_ws_vlm[11] * xsc);
        const float128 s1 = fp8v2_sigmoid_x2(g1);
        const float128 h1 = v_f32_mul_x2_b(v_f32_mul_x2_b(g1, s1.v1, s1.v2), u1.v1, u1.v2);

        const float128 g2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb2), sh_ws_vlm[4]  * xsc, sh_ws_vlm[5]  * xsc);
        const float128 u2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub2), sh_ws_vlm[12] * xsc, sh_ws_vlm[13] * xsc);
        const float128 s2 = fp8v2_sigmoid_x2(g2);
        const float128 h2 = v_f32_mul_x2_b(v_f32_mul_x2_b(g2, s2.v1, s2.v2), u2.v1, u2.v2);

        const float128 g3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb3), sh_ws_vlm[6]  * xsc, sh_ws_vlm[7]  * xsc);
        const float128 u3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub3), sh_ws_vlm[14] * xsc, sh_ws_vlm[15] * xsc);
        const float128 s3 = fp8v2_sigmoid_x2(g3);
        const float128 h3 = v_f32_mul_x2_b(v_f32_mul_x2_b(g3, s3.v1, s3.v2), u3.v1, u3.v2);

        float64 m0 = v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2));
        float64 m1 = v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2));
        float64 m2 = v_f32_max_b(v_f32_abs_b(h2.v1), v_f32_abs_b(h2.v2));
        float64 m3 = v_f32_max_b(v_f32_abs_b(h3.v1), v_f32_abs_b(h3.v2));
        const float64 mx  = fp8v2_max64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), c4, c2, c1);
        const float64 hsc = (mx + 1e-8f) * (1.0f / 240.0f);
        const float64 inv = dm_rcp(hsc);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_hsc, hsc, 0, 0);

        const bfloat128 q0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h0, inv, inv));
        const bfloat128 q1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h1, inv, inv));
        const bfloat128 q2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h2, inv, inv));
        const bfloat128 q3 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h3, inv, inv));
        v_f8_st_tnsr((int5){0,   r, 0, 0, 0}, out_hf8, fp8v2_pack_pair256(q0, q1));
        v_f8_st_tnsr((int5){256, r, 0, 0, 0}, out_hf8, fp8v2_pack_pair256(q2, q3));
    }
}
#endif

// =================================================================================================
// KERNEL 9: qwen4_fp8_vmoe_w13 — Rocket v4 Split-K Decode MoE Stage 1 (w13)
//   - 16x-pipelined SRAM topk preload + manual 8x-unrolled eid_map clear + 1-pass direct item builder
//   - 1-load VRF-shuffle w13_s ([64, 2, 256] F32 = zero HBM scalar stalls!)
//   - Emits per-TPC packed SK2=4 task table out_tasks[128, 24] I32 SRAM -> ZERO dedup in vmoe_w2!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 9)

__local__ int     vm9_tk_buf[96];
__local__ int     vm9_eid_map[256];
__local__ int     vm9_ieid[128];
__local__ int     vm9_icnt[128];
__local__ int     vm9_its[128 * 4];
__local__ int     vm9_ord_bkt[4][96];
__local__ int     vm9_ord_cnt[4];
__local__ int     vm9_ord_id[128];
__local__ int     vm9_my_tasks[32];
__local__ int     vm9_ets[4];
__local__ int     vm9_ejs[4];
__local__ float64 vm9_vlm[32];

// 1-row 4-N-group (1024 B contiguous!) MAC + reload k+4 (16 VRF b + 16 VRF ring = 32 VRF, 0 RAW stalls!)
#define VM9_C1_ROW(WT, W0, W1, W2, W3, XF, DO_LD) do {                                                \
    const minifloat _x = vmd_b2f8((XF));                                                              \
    b0 = v_f8_mac_acc32_b((W0), _x, b0, 0);                                                           \
    b1 = v_f8_mac_acc32_b((W1), _x, b1, 0);                                                           \
    b2 = v_f8_mac_acc32_b((W2), _x, b2, 0);                                                           \
    b3 = v_f8_mac_acc32_b((W3), _x, b3, 0);                                                           \
    if (DO_LD) {                                                                                      \
        wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;                                           \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS);                                                    \
        (W1) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS);                                                    \
        (W2) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS);                                                    \
        (W3) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS);                                                    \
    }                                                                                                 \
} while (0)

#define VM9_C2_2G_STEP(WT, W0, W1, U0, U1, PA, PB, DO_LD) do {                                        \
    const minifloat _a0 = vmd_b2f8((PA)),      _b0 = vmd_b2f8((PB));                                  \
    const minifloat _a1 = vmd_b2f8((PA) >> 8), _b1 = vmd_b2f8((PB) >> 8);                             \
    b0 = v_f8_mac_acc32_b((W0), _a0, b0, 0); c0 = v_f8_mac_acc32_b((U0), _a0, c0, 0);                 \
    b1 = v_f8_mac_acc32_b((W0), _b0, b1, 0); c1 = v_f8_mac_acc32_b((U0), _b0, c1, 0);                 \
    b0 = v_f8_mac_acc32_b((W1), _a1, b0, 0); c0 = v_f8_mac_acc32_b((U1), _a1, c0, 0);                 \
    b1 = v_f8_mac_acc32_b((W1), _b1, b1, 0); c1 = v_f8_mac_acc32_b((U1), _b1, c1, 0);                 \
    if (DO_LD) {                                                                                      \
        wc0[1] += 2; wc1[1] += 2; uc0[1] += 2; uc1[1] += 2;                                           \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); (U0) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS);         \
        (W1) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); (U1) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS);         \
    }                                                                                                 \
} while (0)

#define VM9_C4_2G_ROW(WT, W0, U0, X0, X1, X2, X3, DO_LD) do {                                         \
    b0 = v_f8_mac_acc32_b((W0), vmd_b2f8((X0)), b0, 0); c0 = v_f8_mac_acc32_b((U0), vmd_b2f8((X0)), c0, 0); \
    b1 = v_f8_mac_acc32_b((W0), vmd_b2f8((X1)), b1, 0); c1 = v_f8_mac_acc32_b((U0), vmd_b2f8((X1)), c1, 0); \
    b2 = v_f8_mac_acc32_b((W0), vmd_b2f8((X2)), b2, 0); c2 = v_f8_mac_acc32_b((U0), vmd_b2f8((X2)), c2, 0); \
    b3 = v_f8_mac_acc32_b((W0), vmd_b2f8((X3)), b3, 0); c3 = v_f8_mac_acc32_b((U0), vmd_b2f8((X3)), c3, 0); \
    if (DO_LD) {                                                                                      \
        wc0[1] += 1; uc0[1] += 1;                                                                     \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); (U0) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS);         \
    }                                                                                                 \
} while (0)

void main(tensor x_f8,      // 0: [2048, R_pad] FP8_143 (SRAM)
          tensor topk_idx,  // 1: [8, R_pad] I32 (SRAM)
          tensor w13_q,     // 2: [1024, 2048, 256] FP8_143 (HBM)
          tensor w13_s,     // 3: [64, 2, 256] F32 (HBM, same memory as [8, 16, 256])
          tensor out_part,  // 4: [256, 4, SK, 8, R_pad] F32 (SRAM)
          tensor out_tasks, // 5: [128, 24] I32 (SRAM: per-TPC packed SK2=4 task table for vmoe_w2!)
          int R, int SK) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || R <= 0 || R > 12) return;
    const int tid = start[1];
    if (tid < 0 || tid >= 24) return;
    const int sk = (SK == 4) ? 4 : 2;
    cache_invalidate(SW_D);

    const uint64 lid = read_lane_id_4b_b();
    const uint64 is_hi = (lid >> 5) & 1u;
    const uint64 sh01_u = ((0u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh23_u = ((2u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh45_u = ((4u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh67_u = ((6u + is_hi) | 0x80u) * 0x01010101u;
    const uchar256 sh01 = *((const uchar256*)&sh01_u);
    const uchar256 sh23 = *((const uchar256*)&sh23_u);
    const uchar256 sh45 = *((const uchar256*)&sh45_u);
    const uchar256 sh67 = *((const uchar256*)&sh67_u);

    // 1. 16x-pipelined SRAM preload of topk_idx
    __global__ int* tp = (__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, topk_idx);
    const int n_tk = R << 3;
    int off = 0;
#pragma loop_unroll(1)
    for (; off + 16 <= n_tk; off += 16) {
        const int a0  = s_i32_ld_g_inc(&tp), a1  = s_i32_ld_g_inc(&tp);
        const int a2  = s_i32_ld_g_inc(&tp), a3  = s_i32_ld_g_inc(&tp);
        const int a4  = s_i32_ld_g_inc(&tp), a5  = s_i32_ld_g_inc(&tp);
        const int a6  = s_i32_ld_g_inc(&tp), a7  = s_i32_ld_g_inc(&tp);
        const int a8  = s_i32_ld_g_inc(&tp), a9  = s_i32_ld_g_inc(&tp);
        const int a10 = s_i32_ld_g_inc(&tp), a11 = s_i32_ld_g_inc(&tp);
        const int a12 = s_i32_ld_g_inc(&tp), a13 = s_i32_ld_g_inc(&tp);
        const int a14 = s_i32_ld_g_inc(&tp), a15 = s_i32_ld_g_inc(&tp);
        vm9_tk_buf[off +  0] = a0;  vm9_tk_buf[off +  1] = a1;  vm9_tk_buf[off +  2] = a2;  vm9_tk_buf[off +  3] = a3;
        vm9_tk_buf[off +  4] = a4;  vm9_tk_buf[off +  5] = a5;  vm9_tk_buf[off +  6] = a6;  vm9_tk_buf[off +  7] = a7;
        vm9_tk_buf[off +  8] = a8;  vm9_tk_buf[off +  9] = a9;  vm9_tk_buf[off + 10] = a10; vm9_tk_buf[off + 11] = a11;
        vm9_tk_buf[off + 12] = a12; vm9_tk_buf[off + 13] = a13; vm9_tk_buf[off + 14] = a14; vm9_tk_buf[off + 15] = a15;
    }
    while (off < n_tk) vm9_tk_buf[off++] = s_i32_ld_g_inc(&tp);

    // 2. Manual 8x-unrolled eid_map clear (32 iters instead of 256!)
#pragma loop_unroll(1)
    for (int e = 0; e < 256; e += 8) {
        vm9_eid_map[e + 0] = -1; vm9_eid_map[e + 1] = -1; vm9_eid_map[e + 2] = -1; vm9_eid_map[e + 3] = -1;
        vm9_eid_map[e + 4] = -1; vm9_eid_map[e + 5] = -1; vm9_eid_map[e + 6] = -1; vm9_eid_map[e + 7] = -1;
    }

    // 3. Direct 1-pass item builder (ZERO ueid/ucnt/uts intermediate copy!)
    int n_items = 0;
#pragma loop_unroll(1)
    for (int i = 0; i < n_tk; ++i) {
        const int eid = vm9_tk_buf[i] & 255;
        const int pk  = ((i & 7) << 8) | (i >> 3);
        int id = vm9_eid_map[eid];
        if (id < 0) {
            id = n_items++;
            vm9_eid_map[eid] = id;
            vm9_ieid[id] = eid;
            vm9_icnt[id] = 1;
            vm9_its[id << 2] = pk;
        } else {
            const int m = vm9_icnt[id];
            vm9_its[(id << 2) + m] = pk;
            vm9_icnt[id] = m + 1;
            if (m == 3) vm9_eid_map[eid] = -1;
        }
    }

    // 4. 1-pass bucket sort by cnt (4..1) + O(1) strided task assignment
    vm9_ord_cnt[0] = 0; vm9_ord_cnt[1] = 0; vm9_ord_cnt[2] = 0; vm9_ord_cnt[3] = 0;
#pragma loop_unroll(1)
    for (int id = 0; id < n_items; ++id) {
        const int b = 4 - vm9_icnt[id];
        vm9_ord_bkt[b][vm9_ord_cnt[b]++] = id;
    }
    int n_ord = 0;
    for (int b = 0; b < 4; ++b) {
        const int c = vm9_ord_cnt[b];
        for (int i = 0; i < c; ++i) vm9_ord_id[n_ord++] = vm9_ord_bkt[b][i];
    }

    int n_my = 0;
    const int tot_tasks = n_ord * sk;
    const int sh = (sk == 4) ? 2 : 1;
    const int mk = sk - 1;
    for (int t = tid; t < tot_tasks; t += 24) {
        vm9_my_tasks[n_my++] = (vm9_ord_id[t >> sh] << 2) | (t & mk);
    }

    // 5. Always emit per-TPC packed SK2=4 task table to SRAM for vmoe_w2 (works for BOTH SK=4 and SK=2!)
    {
        const int tot_w2 = n_ord << 2;
        const int n_w2   = (tid < tot_w2) ? (((tot_w2 - 1 - tid) / 24) + 1) : 0;
        int5 oc = {0, tid, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, out_tasks), n_w2);
        oc[0] += 1;
#pragma loop_unroll(1)
        for (int t = tid; t < tot_w2; t += 24) {
            const int id  = vm9_ord_id[t >> 2];
            const int kb  = t & 3;
            const int e   = vm9_ieid[id];
            const int cnt = vm9_icnt[id];
            const int p0  = vm9_its[(id << 2) + 0];
            const int p1  = (cnt > 1) ? vm9_its[(id << 2) + 1] : p0;
            const int p2  = (cnt > 2) ? vm9_its[(id << 2) + 2] : p0;
            const int p3  = (cnt > 3) ? vm9_its[(id << 2) + 3] : p2;
            s_i32_st_g((__global__ int*)gen_addr(oc, out_tasks), (e << 16) | (cnt << 8) | kb); oc[0] += 1;
            s_i32_st_g((__global__ int*)gen_addr(oc, out_tasks), (p1 << 16) | p0);              oc[0] += 1;
            s_i32_st_g((__global__ int*)gen_addr(oc, out_tasks), (p3 << 16) | p2);              oc[0] += 1;
        }
    }
    if (n_my == 0) return;

    const int n_kb_task = (sk == 4) ? 4 : 8;
#pragma loop_unroll(1)
    for (int mi = 0; mi < n_my; ++mi) {
        const int tk     = vm9_my_tasks[mi];
        const int id     = tk >> 2;
        const int ks     = tk & 3;
        const int kb_beg = ks * n_kb_task;
        const int kb_end = kb_beg + n_kb_task;
        const int k_beg  = kb_beg << 7;
        const int e      = vm9_ieid[id];
        const int cnt    = vm9_icnt[id];
        for (int j = 0; j < cnt; ++j) {
            const int pk = vm9_its[(id << 2) + j];
            vm9_ets[j] = pk & 255;
            vm9_ejs[j] = pk >> 8;
        }
        const int ts0 = vm9_ets[0], js0 = vm9_ejs[0];
        const int ts1 = (cnt > 1) ? vm9_ets[1] : ts0;
        const int ts2 = (cnt > 2) ? vm9_ets[2] : ts0;
        const int ts3 = (cnt > 3) ? vm9_ets[3] : ts2;
        const float64 ws_vec = v_f32_ld_tnsr_b((int5){0, (kb_beg >> 3), e, 0, 0}, w13_s, SW_L0CS);

        if (cnt == 1) {
            int5 wc0 = {0,   k_beg, e, 0, 0}, wc1 = {256, k_beg, e, 0, 0};
            int5 wc2 = {512, k_beg, e, 0, 0}, wc3 = {768, k_beg, e, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);
            wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
            minifloat256 u0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
            minifloat256 u2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);
            wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
            minifloat256 v0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), v1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
            minifloat256 v2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), v3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);
            wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
            minifloat256 z0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), z1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
            minifloat256 z2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), z3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);
            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){k_beg, ts0, 0, 0, 0}, x_f8);
            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
            const float64 zf = 0.0f;
#pragma loop_unroll(1)
            for (int i = 0; i < 16; ++i) vm9_vlm[i] = zf;
#pragma loop_unroll(1)
            for (int kb = kb_beg; kb < kb_end; ++kb) {
                const int last_kb = (kb == kb_end - 1);
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
#pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    const unsigned int c0 = p0; p0 = p1;
                    if (s < 30 || !last_kb) p1 = s_u32_ld_g_inc(&xp);
                    VM9_C1_ROW(w13_q, w0, w1, w2, w3, c0,       1);
                    VM9_C1_ROW(w13_q, u0, u1, u2, u3, c0 >> 8,  1);
                    VM9_C1_ROW(w13_q, v0, v1, v2, v3, c0 >> 16, 1);
                    VM9_C1_ROW(w13_q, z0, z1, z2, z3, c0 >> 24, 1);
                }
                const unsigned int cl = p0;
                if (!last_kb) {
                    p0 = p1; p1 = s_u32_ld_g_inc(&xp);
                    VM9_C1_ROW(w13_q, w0, w1, w2, w3, cl,       1);
                    VM9_C1_ROW(w13_q, u0, u1, u2, u3, cl >> 8,  1);
                    VM9_C1_ROW(w13_q, v0, v1, v2, v3, cl >> 16, 1);
                    VM9_C1_ROW(w13_q, z0, z1, z2, z3, cl >> 24, 1);
                } else {
                    VM9_C1_ROW(w13_q, w0, w1, w2, w3, cl,       0);
                    VM9_C1_ROW(w13_q, u0, u1, u2, u3, cl >> 8,  0);
                    VM9_C1_ROW(w13_q, v0, v1, v2, v3, cl >> 16, 0);
                    VM9_C1_ROW(w13_q, z0, z1, z2, z3, cl >> 24, 0);
                }
                const float64 w8  = vmd_select_ws_kb_nh(ws_vec, (kb & 7) >> 1, kb & 1);
                const float64 sv0 = v_f32_shuffle_b(w8, sh01, 0, 0), sv1 = v_f32_shuffle_b(w8, sh23, 0, 0);
                const float64 sv2 = v_f32_shuffle_b(w8, sh45, 0, 0), sv3 = v_f32_shuffle_b(w8, sh67, 0, 0);
                vm9_vlm[0]  = v_f32_mac_b(b0.v1, sv0, vm9_vlm[0]);  vm9_vlm[1]  = v_f32_mac_b(b0.v2, sv0, vm9_vlm[1]);
                vm9_vlm[2]  = v_f32_mac_b(b0.v3, sv0, vm9_vlm[2]);  vm9_vlm[3]  = v_f32_mac_b(b0.v4, sv0, vm9_vlm[3]);
                vm9_vlm[4]  = v_f32_mac_b(b1.v1, sv1, vm9_vlm[4]);  vm9_vlm[5]  = v_f32_mac_b(b1.v2, sv1, vm9_vlm[5]);
                vm9_vlm[6]  = v_f32_mac_b(b1.v3, sv1, vm9_vlm[6]);  vm9_vlm[7]  = v_f32_mac_b(b1.v4, sv1, vm9_vlm[7]);
                vm9_vlm[8]  = v_f32_mac_b(b2.v1, sv2, vm9_vlm[8]);  vm9_vlm[9]  = v_f32_mac_b(b2.v2, sv2, vm9_vlm[9]);
                vm9_vlm[10] = v_f32_mac_b(b2.v3, sv2, vm9_vlm[10]); vm9_vlm[11] = v_f32_mac_b(b2.v4, sv2, vm9_vlm[11]);
                vm9_vlm[12] = v_f32_mac_b(b3.v1, sv3, vm9_vlm[12]); vm9_vlm[13] = v_f32_mac_b(b3.v2, sv3, vm9_vlm[13]);
                vm9_vlm[14] = v_f32_mac_b(b3.v3, sv3, vm9_vlm[14]); vm9_vlm[15] = v_f32_mac_b(b3.v4, sv3, vm9_vlm[15]);
            }
#pragma loop_unroll(1)
            for (int g = 0; g < 4; ++g) {
                v_f32_st_tnsr((int5){0,   g, ks, js0, ts0}, out_part, vm9_vlm[(g << 2) + 0]);
                v_f32_st_tnsr((int5){64,  g, ks, js0, ts0}, out_part, vm9_vlm[(g << 2) + 1]);
                v_f32_st_tnsr((int5){128, g, ks, js0, ts0}, out_part, vm9_vlm[(g << 2) + 2]);
                v_f32_st_tnsr((int5){192, g, ks, js0, ts0}, out_part, vm9_vlm[(g << 2) + 3]);
            }
        } else if (cnt == 2) {
#pragma loop_unroll(1)
            for (int gp = 0; gp < 4; gp += 2) {
                const int n0 = gp << 8, n1 = (gp + 1) << 8;
                int5 wc0 = {n0, k_beg + 0, e, 0, 0}, wc1 = {n0, k_beg + 1, e, 0, 0};
                int5 uc0 = {n1, k_beg + 0, e, 0, 0}, uc1 = {n1, k_beg + 1, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                wc0[1] += 2; wc1[1] += 2; uc0[1] += 2; uc1[1] += 2;
                minifloat256 w2 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts0, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts1, 0, 0, 0}, x_f8);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                const float64 z0 = 0.0f;
#pragma loop_unroll(1)
                for (int i = 0; i < 16; ++i) vm9_vlm[i] = z0;
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int last_kb = (kb == kb_end - 1);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        const unsigned int ca = pa0, cb = pb0;
                        pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                        VM9_C2_2G_STEP(w13_q, w0, w1, u0, u1, ca,       cb,       1);
                        VM9_C2_2G_STEP(w13_q, w2, w3, u2, u3, ca >> 16, cb >> 16, 1);
                    }
                    const unsigned int ca = pa0, cb = pb0;
                    if (!last_kb) {
                        pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                        VM9_C2_2G_STEP(w13_q, w0, w1, u0, u1, ca,       cb,       1);
                        VM9_C2_2G_STEP(w13_q, w2, w3, u2, u3, ca >> 16, cb >> 16, 1);
                    } else {
                        VM9_C2_2G_STEP(w13_q, w0, w1, u0, u1, ca,       cb,       0);
                        VM9_C2_2G_STEP(w13_q, w2, w3, u2, u3, ca >> 16, cb >> 16, 0);
                    }
                    const float64 w8  = vmd_select_ws_kb_nh(ws_vec, (kb & 7) >> 1, kb & 1);
                    const float64 sv0 = (gp == 0) ? v_f32_shuffle_b(w8, sh01, 0, 0) : v_f32_shuffle_b(w8, sh45, 0, 0);
                    const float64 sv1 = (gp == 0) ? v_f32_shuffle_b(w8, sh23, 0, 0) : v_f32_shuffle_b(w8, sh67, 0, 0);
                    vm9_vlm[0]  = v_f32_mac_b(b0.v1, sv0, vm9_vlm[0]);  vm9_vlm[1]  = v_f32_mac_b(b0.v2, sv0, vm9_vlm[1]);
                    vm9_vlm[2]  = v_f32_mac_b(b0.v3, sv0, vm9_vlm[2]);  vm9_vlm[3]  = v_f32_mac_b(b0.v4, sv0, vm9_vlm[3]);
                    vm9_vlm[4]  = v_f32_mac_b(b1.v1, sv0, vm9_vlm[4]);  vm9_vlm[5]  = v_f32_mac_b(b1.v2, sv0, vm9_vlm[5]);
                    vm9_vlm[6]  = v_f32_mac_b(b1.v3, sv0, vm9_vlm[6]);  vm9_vlm[7]  = v_f32_mac_b(b1.v4, sv0, vm9_vlm[7]);
                    vm9_vlm[8]  = v_f32_mac_b(c0.v1, sv1, vm9_vlm[8]);  vm9_vlm[9]  = v_f32_mac_b(c0.v2, sv1, vm9_vlm[9]);
                    vm9_vlm[10] = v_f32_mac_b(c0.v3, sv1, vm9_vlm[10]); vm9_vlm[11] = v_f32_mac_b(c0.v4, sv1, vm9_vlm[11]);
                    vm9_vlm[12] = v_f32_mac_b(c1.v1, sv1, vm9_vlm[12]); vm9_vlm[13] = v_f32_mac_b(c1.v2, sv1, vm9_vlm[13]);
                    vm9_vlm[14] = v_f32_mac_b(c1.v3, sv1, vm9_vlm[14]); vm9_vlm[15] = v_f32_mac_b(c1.v4, sv1, vm9_vlm[15]);
                }
#pragma loop_unroll(1)
                for (int ei = 0; ei < 2; ++ei) {
                    const int jj = vm9_ejs[ei], tt = vm9_ets[ei], b = ei << 2;
                    v_f32_st_tnsr((int5){0,   gp,     ks, jj, tt}, out_part, vm9_vlm[b + 0]);
                    v_f32_st_tnsr((int5){64,  gp,     ks, jj, tt}, out_part, vm9_vlm[b + 1]);
                    v_f32_st_tnsr((int5){128, gp,     ks, jj, tt}, out_part, vm9_vlm[b + 2]);
                    v_f32_st_tnsr((int5){192, gp,     ks, jj, tt}, out_part, vm9_vlm[b + 3]);
                    v_f32_st_tnsr((int5){0,   gp + 1, ks, jj, tt}, out_part, vm9_vlm[8 + b + 0]);
                    v_f32_st_tnsr((int5){64,  gp + 1, ks, jj, tt}, out_part, vm9_vlm[8 + b + 1]);
                    v_f32_st_tnsr((int5){128, gp + 1, ks, jj, tt}, out_part, vm9_vlm[8 + b + 2]);
                    v_f32_st_tnsr((int5){192, gp + 1, ks, jj, tt}, out_part, vm9_vlm[8 + b + 3]);
                }
            }
        } else {
#pragma loop_unroll(1)
            for (int gp = 0; gp < 4; gp += 2) {
                const int n0 = gp << 8, n1 = (gp + 1) << 8;
                int5 wc0 = {n0, k_beg, e, 0, 0}, uc0 = {n1, k_beg, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                wc0[1] += 1; uc0[1] += 1;
                minifloat256 w1 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts0, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts1, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts2, 0, 0, 0}, x_f8);
                __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){k_beg, ts3, 0, 0, 0}, x_f8);
                unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
                const float64 z0 = 0.0f;
#pragma loop_unroll(1)
                for (int i = 0; i < 32; ++i) vm9_vlm[i] = z0;
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int last_kb = (kb == kb_end - 1);
                    float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                    float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                    for (int s = 0; s < 31; ++s) {
                        const unsigned int a0_ = p0, a1_ = p1, a2_ = p2, a3_ = p3;
                        p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                        p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_,       a1_,       a2_,       a3_,       1);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 8,  a1_ >> 8,  a2_ >> 8,  a3_ >> 8,  1);
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_ >> 16, a1_ >> 16, a2_ >> 16, a3_ >> 16, 1);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 24, a1_ >> 24, a2_ >> 24, a3_ >> 24, 1);
                    }
                    const unsigned int a0_ = p0, a1_ = p1, a2_ = p2, a3_ = p3;
                    if (!last_kb) {
                        p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                        p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_,       a1_,       a2_,       a3_,       1);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 8,  a1_ >> 8,  a2_ >> 8,  a3_ >> 8,  1);
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_ >> 16, a1_ >> 16, a2_ >> 16, a3_ >> 16, 1);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 24, a1_ >> 24, a2_ >> 24, a3_ >> 24, 1);
                    } else {
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_,       a1_,       a2_,       a3_,       1);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 8,  a1_ >> 8,  a2_ >> 8,  a3_ >> 8,  1);
                        VM9_C4_2G_ROW(w13_q, w0, u0, a0_ >> 16, a1_ >> 16, a2_ >> 16, a3_ >> 16, 0);
                        VM9_C4_2G_ROW(w13_q, w1, u1, a0_ >> 24, a1_ >> 24, a2_ >> 24, a3_ >> 24, 0);
                    }
                    const float64 w8  = vmd_select_ws_kb_nh(ws_vec, (kb & 7) >> 1, kb & 1);
                    const float64 sv0 = (gp == 0) ? v_f32_shuffle_b(w8, sh01, 0, 0) : v_f32_shuffle_b(w8, sh45, 0, 0);
                    const float64 sv1 = (gp == 0) ? v_f32_shuffle_b(w8, sh23, 0, 0) : v_f32_shuffle_b(w8, sh67, 0, 0);
                    vm9_vlm[0]  = v_f32_mac_b(b0.v1, sv0, vm9_vlm[0]);  vm9_vlm[1]  = v_f32_mac_b(b0.v2, sv0, vm9_vlm[1]);
                    vm9_vlm[2]  = v_f32_mac_b(b0.v3, sv0, vm9_vlm[2]);  vm9_vlm[3]  = v_f32_mac_b(b0.v4, sv0, vm9_vlm[3]);
                    vm9_vlm[4]  = v_f32_mac_b(b1.v1, sv0, vm9_vlm[4]);  vm9_vlm[5]  = v_f32_mac_b(b1.v2, sv0, vm9_vlm[5]);
                    vm9_vlm[6]  = v_f32_mac_b(b1.v3, sv0, vm9_vlm[6]);  vm9_vlm[7]  = v_f32_mac_b(b1.v4, sv0, vm9_vlm[7]);
                    vm9_vlm[8]  = v_f32_mac_b(b2.v1, sv0, vm9_vlm[8]);  vm9_vlm[9]  = v_f32_mac_b(b2.v2, sv0, vm9_vlm[9]);
                    vm9_vlm[10] = v_f32_mac_b(b2.v3, sv0, vm9_vlm[10]); vm9_vlm[11] = v_f32_mac_b(b2.v4, sv0, vm9_vlm[11]);
                    vm9_vlm[12] = v_f32_mac_b(b3.v1, sv0, vm9_vlm[12]); vm9_vlm[13] = v_f32_mac_b(b3.v2, sv0, vm9_vlm[13]);
                    vm9_vlm[14] = v_f32_mac_b(b3.v3, sv0, vm9_vlm[14]); vm9_vlm[15] = v_f32_mac_b(b3.v4, sv0, vm9_vlm[15]);
                    vm9_vlm[16] = v_f32_mac_b(c0.v1, sv1, vm9_vlm[16]); vm9_vlm[17] = v_f32_mac_b(c0.v2, sv1, vm9_vlm[17]);
                    vm9_vlm[18] = v_f32_mac_b(c0.v3, sv1, vm9_vlm[18]); vm9_vlm[19] = v_f32_mac_b(c0.v4, sv1, vm9_vlm[19]);
                    vm9_vlm[20] = v_f32_mac_b(c1.v1, sv1, vm9_vlm[20]); vm9_vlm[21] = v_f32_mac_b(c1.v2, sv1, vm9_vlm[21]);
                    vm9_vlm[22] = v_f32_mac_b(c1.v3, sv1, vm9_vlm[22]); vm9_vlm[23] = v_f32_mac_b(c1.v4, sv1, vm9_vlm[23]);
                    vm9_vlm[24] = v_f32_mac_b(c2.v1, sv1, vm9_vlm[24]); vm9_vlm[25] = v_f32_mac_b(c2.v2, sv1, vm9_vlm[25]);
                    vm9_vlm[26] = v_f32_mac_b(c2.v3, sv1, vm9_vlm[26]); vm9_vlm[27] = v_f32_mac_b(c2.v4, sv1, vm9_vlm[27]);
                    vm9_vlm[28] = v_f32_mac_b(c3.v1, sv1, vm9_vlm[28]); vm9_vlm[29] = v_f32_mac_b(c3.v2, sv1, vm9_vlm[29]);
                    vm9_vlm[30] = v_f32_mac_b(c3.v3, sv1, vm9_vlm[30]); vm9_vlm[31] = v_f32_mac_b(c3.v4, sv1, vm9_vlm[31]);
                }
#pragma loop_unroll(1)
                for (int ei = 0; ei < cnt; ++ei) {
                    const int jj = vm9_ejs[ei], tt = vm9_ets[ei], b = ei << 2;
                    v_f32_st_tnsr((int5){0,   gp,     ks, jj, tt}, out_part, vm9_vlm[b + 0]);
                    v_f32_st_tnsr((int5){64,  gp,     ks, jj, tt}, out_part, vm9_vlm[b + 1]);
                    v_f32_st_tnsr((int5){128, gp,     ks, jj, tt}, out_part, vm9_vlm[b + 2]);
                    v_f32_st_tnsr((int5){192, gp,     ks, jj, tt}, out_part, vm9_vlm[b + 3]);
                    v_f32_st_tnsr((int5){0,   gp + 1, ks, jj, tt}, out_part, vm9_vlm[16 + b + 0]);
                    v_f32_st_tnsr((int5){64,  gp + 1, ks, jj, tt}, out_part, vm9_vlm[16 + b + 1]);
                    v_f32_st_tnsr((int5){128, gp + 1, ks, jj, tt}, out_part, vm9_vlm[16 + b + 2]);
                    v_f32_st_tnsr((int5){192, gp + 1, ks, jj, tt}, out_part, vm9_vlm[16 + b + 3]);
                }
            }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 10: qwen4_fp8_vmoe_w2 — Rocket v4 ZERO-DEDUP SK2=4 Stage 2 (w2)
//   - Reads pre-built per-TPC task table in_tasks[128, 24] I32 SRAM from vmoe_w13 (12x-pipelined, ~0.3 us!)
//   - 1-load VRF-shuffle w2_s ([64, 256] F32 = 0.05 us scale overhead!)
//   - Writes raw F32 partials out_part[256, 8, 4, 8, R_pad] (2 MiB SRAM) -> reduced in vmoe_fin (bit 29)!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 10)

__local__ int vm10_tasks[96];

#define VM10_C1_4G_ROW(WT, W0, W1, W2, W3, XF, DO_LD) do {                                            \
    const minifloat _x = vmd_b2f8((XF));                                                              \
    b0 = v_f8_mac_acc32_b((W0), _x, b0, 0);                                                           \
    b1 = v_f8_mac_acc32_b((W1), _x, b1, 0);                                                           \
    b2 = v_f8_mac_acc32_b((W2), _x, b2, 0);                                                           \
    b3 = v_f8_mac_acc32_b((W3), _x, b3, 0);                                                           \
    if (DO_LD) {                                                                                      \
        wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;                                           \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS);                                                    \
        (W1) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS);                                                    \
        (W2) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS);                                                    \
        (W3) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS);                                                    \
    }                                                                                                 \
} while (0)

#define VM10_C2_2G_STEP(WT, W0, W1, U0, U1, PA, PB, DO_LD) do {                                       \
    const minifloat _a0 = vmd_b2f8((PA)),      _b0 = vmd_b2f8((PB));                                  \
    const minifloat _a1 = vmd_b2f8((PA) >> 8), _b1 = vmd_b2f8((PB) >> 8);                             \
    b0 = v_f8_mac_acc32_b((W0), _a0, b0, 0); c0 = v_f8_mac_acc32_b((U0), _a0, c0, 0);                 \
    b1 = v_f8_mac_acc32_b((W0), _b0, b1, 0); c1 = v_f8_mac_acc32_b((U0), _b0, c1, 0);                 \
    b0 = v_f8_mac_acc32_b((W1), _a1, b0, 0); c0 = v_f8_mac_acc32_b((U1), _a1, c0, 0);                 \
    b1 = v_f8_mac_acc32_b((W1), _b1, b1, 0); c1 = v_f8_mac_acc32_b((U1), _b1, c1, 0);                 \
    if (DO_LD) {                                                                                      \
        wc0[1] += 2; wc1[1] += 2; uc0[1] += 2; uc1[1] += 2;                                           \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); (U0) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS);         \
        (W1) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); (U1) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS);         \
    }                                                                                                 \
} while (0)

#define VM10_C4_2G_ROW(WT, W0, U0, X0, X1, X2, X3, DO_LD) do {                                        \
    b0 = v_f8_mac_acc32_b((W0), vmd_b2f8((X0)), b0, 0); c0 = v_f8_mac_acc32_b((U0), vmd_b2f8((X0)), c0, 0); \
    b1 = v_f8_mac_acc32_b((W0), vmd_b2f8((X1)), b1, 0); c1 = v_f8_mac_acc32_b((U0), vmd_b2f8((X1)), c1, 0); \
    b2 = v_f8_mac_acc32_b((W0), vmd_b2f8((X2)), b2, 0); c2 = v_f8_mac_acc32_b((U0), vmd_b2f8((X2)), c2, 0); \
    b3 = v_f8_mac_acc32_b((W0), vmd_b2f8((X3)), b3, 0); c3 = v_f8_mac_acc32_b((U0), vmd_b2f8((X3)), c3, 0); \
    if (DO_LD) {                                                                                      \
        wc0[1] += 1; uc0[1] += 1;                                                                     \
        (W0) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); (U0) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS);         \
    }                                                                                                 \
} while (0)

#define VM10_ST4(G, KB, JS, TS, BV, SV) do {                                                          \
    v_f32_st_tnsr((int5){  0, (G), (KB), (JS), (TS)}, out_part, (BV).v1 * (SV));                      \
    v_f32_st_tnsr((int5){ 64, (G), (KB), (JS), (TS)}, out_part, (BV).v2 * (SV));                      \
    v_f32_st_tnsr((int5){128, (G), (KB), (JS), (TS)}, out_part, (BV).v3 * (SV));                      \
    v_f32_st_tnsr((int5){192, (G), (KB), (JS), (TS)}, out_part, (BV).v4 * (SV));                      \
} while (0)

void main(tensor in_tasks,  // 0: [128, 24] I32 (SRAM: pre-built by vmoe_w13! ZERO dedup here!)
          tensor in_hbuf,   // 1: [64, 4, 8, R_pad] I32 (SRAM, written by vmoe_swiglu_red!)
          tensor w2_q,      // 2: [2048, 512, 256] FP8_143 (HBM)
          tensor w2_s,      // 3: [64, 256] F32 (HBM, same memory as [16, 4, 256])
          tensor out_part,  // 4: [256, 8, 4, 8, R_pad] F32 (SRAM)
          int R, int flags) {
    (void)flags;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || R <= 0 || R > 12) return;
    const int tid = start[1];
    if (tid < 0 || tid >= 24) return;
    cache_invalidate(SW_D);

    __global__ int* it = (__global__ int*)gen_addr((int5){0, tid, 0, 0, 0}, in_tasks);
    const int n_my = s_i32_ld_g_inc(&it);
    if (n_my <= 0) return;

    const int n_w = n_my * 3;
    int off = 0;
#pragma loop_unroll(1)
    for (; off + 12 <= n_w; off += 12) {
        const int a0 = s_i32_ld_g_inc(&it), a1 = s_i32_ld_g_inc(&it), a2  = s_i32_ld_g_inc(&it);
        const int a3 = s_i32_ld_g_inc(&it), a4 = s_i32_ld_g_inc(&it), a5  = s_i32_ld_g_inc(&it);
        const int a6 = s_i32_ld_g_inc(&it), a7 = s_i32_ld_g_inc(&it), a8  = s_i32_ld_g_inc(&it);
        const int a9 = s_i32_ld_g_inc(&it), a10= s_i32_ld_g_inc(&it), a11 = s_i32_ld_g_inc(&it);
        vm10_tasks[off + 0] = a0; vm10_tasks[off + 1] = a1; vm10_tasks[off + 2]  = a2;
        vm10_tasks[off + 3] = a3; vm10_tasks[off + 4] = a4; vm10_tasks[off + 5]  = a5;
        vm10_tasks[off + 6] = a6; vm10_tasks[off + 7] = a7; vm10_tasks[off + 8]  = a8;
        vm10_tasks[off + 9] = a9; vm10_tasks[off + 10]= a10;vm10_tasks[off + 11] = a11;
    }
    while (off < n_w) vm10_tasks[off++] = s_i32_ld_g_inc(&it);

    const uint64 lid = read_lane_id_4b_b();
    const uint64 is_hi = (lid >> 5) & 1u;
    const uint64 sh01_u = ((0u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh23_u = ((2u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh45_u = ((4u + is_hi) | 0x80u) * 0x01010101u;
    const uint64 sh67_u = ((6u + is_hi) | 0x80u) * 0x01010101u;
    const uchar256 sh01 = *((const uchar256*)&sh01_u);
    const uchar256 sh23 = *((const uchar256*)&sh23_u);
    const uchar256 sh45 = *((const uchar256*)&sh45_u);
    const uchar256 sh67 = *((const uchar256*)&sh67_u);

#pragma loop_unroll(1)
    for (int mi = 0; mi < n_my; ++mi) {
        const int w0_i  = vm10_tasks[mi * 3 + 0];
        const int w1_i  = vm10_tasks[mi * 3 + 1];
        const int w2_i  = vm10_tasks[mi * 3 + 2];
        const int e     = (w0_i >> 16) & 255;
        const int cnt   = (w0_i >> 8) & 15;
        const int kb    = w0_i & 3;
        const int k_beg = kb << 7;
        const int p0_pk = w1_i & 0xffff, p1_pk = (w1_i >> 16) & 0xffff;
        const int p2_pk = w2_i & 0xffff, p3_pk = (w2_i >> 16) & 0xffff;
        const int ts0 = p0_pk & 255, js0 = p0_pk >> 8;
        const int ts1 = p1_pk & 255, js1 = p1_pk >> 8;
        const int ts2 = p2_pk & 255, js2 = p2_pk >> 8;
        const int ts3 = p3_pk & 255, js3 = p3_pk >> 8;

        const float64 ws_vec = v_f32_ld_tnsr_b((int5){0, e, 0, 0, 0}, w2_s, SW_L0CS);
        if (cnt == 1) {
            const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js0, ts0, 0}, in_hbuf));
#pragma loop_unroll(1)
            for (int nh = 0; nh < 2; ++nh) {
                const int g_base = nh << 2;
                const int n_base = nh << 10;
                int5 wc0 = {n_base +   0, k_beg, e, 0, 0}, wc1 = {n_base + 256, k_beg, e, 0, 0};
                int5 wc2 = {n_base + 512, k_beg, e, 0, 0}, wc3 = {n_base + 768, k_beg, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
                minifloat256 u0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                minifloat256 u2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
                minifloat256 v0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), v1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                minifloat256 v2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), v3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                wc0[1] += 1; wc1[1] += 1; wc2[1] += 1; wc3[1] += 1;
                minifloat256 z0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), z1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                minifloat256 z2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), z3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, in_hbuf);
                unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
#pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    const unsigned int c0 = p0; p0 = p1;
                    if (s < 30) p1 = s_u32_ld_g_inc(&xp);
                    VM10_C1_4G_ROW(w2_q, w0, w1, w2, w3, c0,       1);
                    VM10_C1_4G_ROW(w2_q, u0, u1, u2, u3, c0 >> 8,  1);
                    VM10_C1_4G_ROW(w2_q, v0, v1, v2, v3, c0 >> 16, 1);
                    VM10_C1_4G_ROW(w2_q, z0, z1, z2, z3, c0 >> 24, 1);
                }
                VM10_C1_4G_ROW(w2_q, w0, w1, w2, w3, p0,       0);
                VM10_C1_4G_ROW(w2_q, u0, u1, u2, u3, p0 >> 8,  0);
                VM10_C1_4G_ROW(w2_q, v0, v1, v2, v3, p0 >> 16, 0);
                VM10_C1_4G_ROW(w2_q, z0, z1, z2, z3, p0 >> 24, 0);
                const float64 w8 = vmd_select_ws_kb_nh(ws_vec, kb, nh) * as0;
                VM10_ST4(g_base + 0, kb, js0, ts0, b0, v_f32_shuffle_b(w8, sh01, 0, 0));
                VM10_ST4(g_base + 1, kb, js0, ts0, b1, v_f32_shuffle_b(w8, sh23, 0, 0));
                VM10_ST4(g_base + 2, kb, js0, ts0, b2, v_f32_shuffle_b(w8, sh45, 0, 0));
                VM10_ST4(g_base + 3, kb, js0, ts0, b3, v_f32_shuffle_b(w8, sh67, 0, 0));
            }
        } else if (cnt == 2) {
            const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js0, ts0, 0}, in_hbuf));
            const float64 as1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js1, ts1, 0}, in_hbuf));
#pragma loop_unroll(1)
            for (int gp = 0; gp < 8; gp += 2) {
                const int n0 = gp << 8, n1 = (gp + 1) << 8;
                int5 wc0 = {n0, k_beg + 0, e, 0, 0}, wc1 = {n0, k_beg + 1, e, 0, 0};
                int5 uc0 = {n1, k_beg + 0, e, 0, 0}, uc1 = {n1, k_beg + 1, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                wc0[1] += 2; wc1[1] += 2; uc0[1] += 2; uc1[1] += 2;
                minifloat256 w2 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, in_hbuf);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, kb, js1, ts1, 0}, in_hbuf);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
#pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    const unsigned int ca = pa0, cb = pb0;
                    pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                    VM10_C2_2G_STEP(w2_q, w0, w1, u0, u1, ca,       cb,       1);
                    VM10_C2_2G_STEP(w2_q, w2, w3, u2, u3, ca >> 16, cb >> 16, 1);
                }
                VM10_C2_2G_STEP(w2_q, w0, w1, u0, u1, pa0,       pb0,       0);
                VM10_C2_2G_STEP(w2_q, w2, w3, u2, u3, pa0 >> 16, pb0 >> 16, 0);
                const float64 w8   = vmd_select_ws_kb_nh(ws_vec, kb, gp >> 2);
                const float64 sv_a = ((gp & 2) == 0) ? v_f32_shuffle_b(w8, sh01, 0, 0) : v_f32_shuffle_b(w8, sh45, 0, 0);
                const float64 sv_b = ((gp & 2) == 0) ? v_f32_shuffle_b(w8, sh23, 0, 0) : v_f32_shuffle_b(w8, sh67, 0, 0);
                VM10_ST4(gp,     kb, js0, ts0, b0, sv_a * as0);
                VM10_ST4(gp,     kb, js1, ts1, b1, sv_a * as1);
                VM10_ST4(gp + 1, kb, js0, ts0, c0, sv_b * as0);
                VM10_ST4(gp + 1, kb, js1, ts1, c1, sv_b * as1);
            }
        } else {
            const float64 as0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js0, ts0, 0}, in_hbuf));
            const float64 as1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js1, ts1, 0}, in_hbuf));
            const float64 as2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js2, ts2, 0}, in_hbuf));
            const float64 as3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){32, kb, js3, ts3, 0}, in_hbuf));
#pragma loop_unroll(1)
            for (int gp = 0; gp < 8; gp += 2) {
                const int n0 = gp << 8, n1 = (gp + 1) << 8;
                int5 wc0 = {n0, k_beg, e, 0, 0}, uc0 = {n1, k_beg, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                wc0[1] += 1; uc0[1] += 1;
                minifloat256 w1 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, kb, js0, ts0, 0}, in_hbuf);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, kb, js1, ts1, 0}, in_hbuf);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){0, kb, js2, ts2, 0}, in_hbuf);
                __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){0, kb, js3, ts3, 0}, in_hbuf);
                unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
                float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
#pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    const unsigned int a0_ = p0, a1_ = p1, a2_ = p2, a3_ = p3;
                    p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                    p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                    VM10_C4_2G_ROW(w2_q, w0, u0, a0_,       a1_,       a2_,       a3_,       1);
                    VM10_C4_2G_ROW(w2_q, w1, u1, a0_ >> 8,  a1_ >> 8,  a2_ >> 8,  a3_ >> 8,  1);
                    VM10_C4_2G_ROW(w2_q, w0, u0, a0_ >> 16, a1_ >> 16, a2_ >> 16, a3_ >> 16, 1);
                    VM10_C4_2G_ROW(w2_q, w1, u1, a0_ >> 24, a1_ >> 24, a2_ >> 24, a3_ >> 24, 1);
                }
                VM10_C4_2G_ROW(w2_q, w0, u0, p0,       p1,       p2,       p3,       1);
                VM10_C4_2G_ROW(w2_q, w1, u1, p0 >> 8,  p1 >> 8,  p2 >> 8,  p3 >> 8,  1);
                VM10_C4_2G_ROW(w2_q, w0, u0, p0 >> 16, p1 >> 16, p2 >> 16, p3 >> 16, 0);
                VM10_C4_2G_ROW(w2_q, w1, u1, p0 >> 24, p1 >> 24, p2 >> 24, p3 >> 24, 0);
                const float64 w8  = vmd_select_ws_kb_nh(ws_vec, kb, gp >> 2);
                const float64 wsv = ((gp & 2) == 0) ? v_f32_shuffle_b(w8, sh01, 0, 0) : v_f32_shuffle_b(w8, sh45, 0, 0);
                const float64 wdv = ((gp & 2) == 0) ? v_f32_shuffle_b(w8, sh23, 0, 0) : v_f32_shuffle_b(w8, sh67, 0, 0);
                VM10_ST4(gp,     kb, js0, ts0, b0, wsv * as0);
                VM10_ST4(gp,     kb, js1, ts1, b1, wsv * as1);
                VM10_ST4(gp,     kb, js2, ts2, b2, wsv * as2);
                VM10_ST4(gp + 1, kb, js0, ts0, c0, wdv * as0);
                VM10_ST4(gp + 1, kb, js1, ts1, c1, wdv * as1);
                VM10_ST4(gp + 1, kb, js2, ts2, c2, wdv * as2);
                if (cnt == 4) {
                    VM10_ST4(gp,     kb, js3, ts3, b3, wsv * as3);
                    VM10_ST4(gp + 1, kb, js3, ts3, c3, wdv * as3);
                }
            }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 11: qwen4_fp8_vmoe_swiglu_red — 24-TPC SRAM Split-K Reduce + SwiGLU + Per-128 FP8 Quant (<6 KiB!)
//   - Optional fused sh_swiglu_quant when R_sh > 0: grid = R * 32 + R_sh (264 = 11 * 24 @ R=8, R_sh=8!)
//   - Bijectively interleaves the R_sh shared-expert rows across R_sh distinct TPCs (0 extra waves!)
//   - Reduces in_part[256, 4, SK, 8, R_pad] F32 across ks in [0..SK), scales by x_sc[r], writes out_hbuf!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 11)

void main(tensor in_part,     // 0: [256, 4, SK, 8, R_pad] F32 (SRAM)
          tensor in_x_sc,     // 1: [R_pad] F32 (SRAM)
          tensor out_hbuf,    // 2: [64, 4, 8, R_pad] I32 (SRAM)
          tensor in_sh_gu,    // 3: [1024, R_pad] BF16 (SRAM, when R_sh > 0)
          tensor in_sh_ws,    // 4: [1024] F32 (HBM pre-interleaved per-128, when R_sh > 0)
          tensor out_sh_hf8,  // 5: [512, R_pad] FP8_143 (SRAM, when R_sh > 0)
          tensor out_sh_hsc,  // 6: [R_pad] F32 (SRAM, when R_sh > 0)
          int R, int SK, int R_sh) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int n_red  = R << 5;  // R * 8 * 4
    const int n_sh   = (R_sh > 0) ? R_sh : 0;
    const int total  = n_red + n_sh;
    const int i_end  = (end[1] < total) ? end[1] : total;
    if (start[1] >= i_end) return;
    const int sk = (SK == 4) ? 4 : 2;
    const int sh_stride = (n_sh > 0) ? (total / n_sh) : 0;
    const int sh_lim    = n_sh * sh_stride;
    cache_invalidate(SW_D);

    const uint64 ulanes   = read_lane_id_4b_b();
    const uint64 l8       = ulanes & 7u;
    const uint64 g1_mask  = ulanes & 8u;
    const uint64 odd_mask = ulanes & 1u;
    const uint64 c4u      = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u      = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u      = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uint64 sh_lh_u  = ((((g1_mask) >> 1) | (l8 >> 1)) | 0x80u) * 0x01010101u;
    const uchar256 c4     = *((const uchar256*)&c4u);
    const uchar256 c2     = *((const uchar256*)&c2u);
    const uchar256 c1     = *((const uchar256*)&c1u);
    const uchar256 sh_lh  = *((const uchar256*)&sh_lh_u);

    int cached_r = -1;
    float64 xs = (float64)0.0f;

#pragma loop_unroll(1)
    for (int it = start[1]; it < i_end; ++it) {
        int v_it = it;
        if (n_sh > 0) {
            if (it < sh_lim) {
                const int q   = it / sh_stride;
                const int rem = it - q * sh_stride;
                if (rem == sh_stride - 1) {
                    const int r = q;
                    const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_x_sc));
                    const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 gb2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 gb3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 ub0 = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 ub1 = v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 ub2 = v_bf16_ld_tnsr_b((int5){768, r, 0, 0, 0}, in_sh_gu, SW_L0CS);
                    const bfloat128 ub3 = v_bf16_ld_tnsr_b((int5){896, r, 0, 0, 0}, in_sh_gu, SW_L0CS);

                    const float128 g0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb0),
                        v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 u0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub0),
                        v_f32_ld_tnsr_b((int5){512, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){576, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 s0 = fp8v2_sigmoid_x2(g0);
                    const float128 h0 = v_f32_mul_x2_b(v_f32_mul_x2_b(g0, s0.v1, s0.v2), u0.v1, u0.v2);

                    const float128 g1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb1),
                        v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 u1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub1),
                        v_f32_ld_tnsr_b((int5){640, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){704, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 s1 = fp8v2_sigmoid_x2(g1);
                    const float128 h1 = v_f32_mul_x2_b(v_f32_mul_x2_b(g1, s1.v1, s1.v2), u1.v1, u1.v2);

                    const float128 g2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb2),
                        v_f32_ld_tnsr_b((int5){256, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){320, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 u2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub2),
                        v_f32_ld_tnsr_b((int5){768, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){832, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 s2 = fp8v2_sigmoid_x2(g2);
                    const float128 h2 = v_f32_mul_x2_b(v_f32_mul_x2_b(g2, s2.v1, s2.v2), u2.v1, u2.v2);

                    const float128 g3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(gb3),
                        v_f32_ld_tnsr_b((int5){384, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){448, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 u3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(ub3),
                        v_f32_ld_tnsr_b((int5){896, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc,
                        v_f32_ld_tnsr_b((int5){960, 0, 0, 0, 0}, in_sh_ws, SW_L0CS) * xsc);
                    const float128 s3 = fp8v2_sigmoid_x2(g3);
                    const float128 h3 = v_f32_mul_x2_b(v_f32_mul_x2_b(g3, s3.v1, s3.v2), u3.v1, u3.v2);

                    const float64 m0 = v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2));
                    const float64 m1 = v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2));
                    const float64 m2 = v_f32_max_b(v_f32_abs_b(h2.v1), v_f32_abs_b(h2.v2));
                    const float64 m3 = v_f32_max_b(v_f32_abs_b(h3.v1), v_f32_abs_b(h3.v2));
                    const float64 mx  = fp8v2_max64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), c4, c2, c1);
                    const float64 hsc = (mx + 1e-8f) * (1.0f / 240.0f);
                    const float64 inv = dm_rcp(hsc);
                    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_sh_hsc, hsc, 0, 0);

                    const bfloat128 q0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h0, inv, inv));
                    const bfloat128 q1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h1, inv, inv));
                    const bfloat128 q2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h2, inv, inv));
                    const bfloat128 q3 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h3, inv, inv));
                    v_f8_st_tnsr((int5){0,   r, 0, 0, 0}, out_sh_hf8, fp8v2_pack_pair256(q0, q1));
                    v_f8_st_tnsr((int5){256, r, 0, 0, 0}, out_sh_hf8, fp8v2_pack_pair256(q2, q3));
                    continue;
                }
                v_it = it - q;
            } else {
                v_it = it - n_sh;
            }
        }
        const int g  = v_it & 3;
        const int js = (v_it >> 2) & 7;
        const int r  = v_it >> 5;
        if (r != cached_r) {
            cached_r = r;
            xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_x_sc));
        }
        float64 v0 = v_f32_ld_tnsr_b((int5){0,   g, 0, js, r}, in_part, SW_L0CS);
        float64 v1 = v_f32_ld_tnsr_b((int5){64,  g, 0, js, r}, in_part, SW_L0CS);
        float64 v2 = v_f32_ld_tnsr_b((int5){128, g, 0, js, r}, in_part, SW_L0CS);
        float64 v3 = v_f32_ld_tnsr_b((int5){192, g, 0, js, r}, in_part, SW_L0CS);
#pragma loop_unroll(1)
        for (int ks = 1; ks < sk; ++ks) {
            v0 += v_f32_ld_tnsr_b((int5){0,   g, ks, js, r}, in_part, SW_L0CS);
            v1 += v_f32_ld_tnsr_b((int5){64,  g, ks, js, r}, in_part, SW_L0CS);
            v2 += v_f32_ld_tnsr_b((int5){128, g, ks, js, r}, in_part, SW_L0CS);
            v3 += v_f32_ld_tnsr_b((int5){192, g, ks, js, r}, in_part, SW_L0CS);
        }
        v0 *= xs; v1 *= xs; v2 *= xs; v3 *= xs;
        const float128 gv = {vmd_combine_lo_f32(v0, v2), vmd_combine_lo_f32(v1, v3)};
        const float128 uv = {vmd_combine_hi_f32(v0, v2), vmd_combine_hi_f32(v1, v3)};
        const float128 sv = fp8v2_sigmoid_x2(gv);
        const float128 hv = v_f32_mul_x2_b(v_f32_mul_x2_b(gv, sv.v1, sv.v2), uv.v1, uv.v2);
        const float64 mx  = fp8v2_max64(v_f32_max_b(v_f32_abs_b(hv.v1), v_f32_abs_b(hv.v2)), c4, c2, c1);
        const float64 scv = (mx + 1e-8f) * (1.0f / 240.0f);
        const float64 inv = dm_rcp(scv);
        const float64 h_ev = vmd_interleave_halves_f32(hv.v1 * inv, sh_lh, g1_mask, odd_mask);
        const float64 h_od = vmd_interleave_halves_f32(hv.v2 * inv, sh_lh, g1_mask, odd_mask);
        const bfloat128 qbf = v_convert_f32_to_bf16_all_b((float64_pair_t){h_ev, h_od});
        const minifloat256 pf8 = vmd_bf16_to_f8_lo128(qbf);
        uint64 vu = *((uint64*)&pf8);
        vu = v_u32_sel_eq_u32_b(ulanes, 32u, as_uint64(scv), vu);
        v_u32_st_tnsr((int5){0, g, js, r, 0}, out_hbuf, vu);
    }
}
#endif

// =================================================================================================
// KERNEL 13: qwen4_fp8_row_quant_pad — Per-Row K-Permuted FP8 Quant + Embedded Scale [2304, R]
//   100% bit-exact to qwen4_fp8_gather_quant(nt_perm=1), runs ONCE per layer overlapped with shared_mlp!
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 13)

__local__ bfloat128 rqp_vlm[64];  // 16 KiB VLM: 4 rows x 16 BF16 vecs (2048 cols)

#define RQP_PACK4_MAX(M0, M1, M2, M3, P_OUT) do {                                                     \
    const float64_pair_t _p0 = v_convert_bf16_to_f32_all_b((M0));                                     \
    const float64_pair_t _p1 = v_convert_bf16_to_f32_all_b((M1));                                     \
    const float64_pair_t _p2 = v_convert_bf16_to_f32_all_b((M2));                                     \
    const float64_pair_t _p3 = v_convert_bf16_to_f32_all_b((M3));                                     \
    float64 _f0 = v_f32_max_b(_p0.v1, _p0.v2), _f1 = v_f32_max_b(_p1.v1, _p1.v2);                     \
    float64 _f2 = v_f32_max_b(_p2.v1, _p2.v2), _f3 = v_f32_max_b(_p3.v1, _p3.v2);                     \
    _f0 = v_f32_max_b(_f0, v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _f0)); \
    _f1 = v_f32_max_b(_f1, v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _f1)); \
    _f2 = v_f32_max_b(_f2, v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _f2)); \
    _f3 = v_f32_max_b(_f3, v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _f3)); \
    _f0 = v_f32_max_b(_f0, v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _f0)); \
    _f1 = v_f32_max_b(_f1, v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _f1)); \
    _f2 = v_f32_max_b(_f2, v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _f2)); \
    _f3 = v_f32_max_b(_f3, v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _f3)); \
    const float64 _f01 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 0, 1, 2, 3, SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1, _f0); \
    const float64 _f23 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 0, 1, 2, 3, SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f2); \
    (P_OUT) = v_f32_mov_dual_group_all_b(_f23, DM_ALL_MASK, 0, 1, 2, 3, SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f01); \
} while (0)

void main(tensor in_x,       // 0: [2048, R] BF16 (HBM)
          tensor out_x_pad,  // 1: [2304, R] FP8_143 (HBM: [0..2047]=K-perm FP8, [2048..2303]=broadcast F32 x_sc!)
          int R) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_beg  = start[1];
    const int r_end  = (end[1] < R) ? end[1] : R;
    if (r_beg >= r_end) return;
    cache_invalidate(SW_D);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    int r = r_beg;
#pragma nounroll
    for (; r + 4 <= r_end; r += 4) {
        bfloat128 mx[4];
#pragma nounroll
        for (int q = 0; q < 4; ++q) {
            bfloat128 m0 = (bfloat128)(bf16)0.0f, m1 = (bfloat128)(bf16)0.0f;
            int5 ci = {0, r + q, 0, 0, 0};
            const int vb = q << 4;
#pragma nounroll
            for (int v = 0; v < 16; v += 2) {
                ci[0] = v << 7;       const bfloat128 a = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);
                ci[0] = (v + 1) << 7; const bfloat128 b = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);
                rqp_vlm[vb + v + 0] = a; rqp_vlm[vb + v + 1] = b;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(a));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(b));
            }
            mx[q] = v_bf16_max_b(m0, m1);
        }
        float64 P;
        RQP_PACK4_MAX(mx[0], mx[1], mx[2], mx[3], P);
        P = v_f32_max_b(P, v_f32_mov_group_b(P, DM_ALL_MASK, DM_SWAP_GRP, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c4, 0, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c2, 0, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c1, 0, P));
        const float64 sc  = (P + 1e-8f) * (1.0f / 240.0f);
        const float64 nv  = -sc;
        float64 ev = as_float64((int64)0x7ef311c3 - as_int64(sc));
        ev = ev * v_f32_mac_b(nv, ev, (float64)2.0f);
        ev = ev * v_f32_mac_b(nv, ev, (float64)2.0f);
        const bfloat128 ia = v_convert_f32_to_bf16_all_b((float64_pair_t){ev, ev});
        const float64 sc0 = sc;
        const float64 sc1 = v_f32_mov_dual_group_all_b(sc, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, sc);
        const float64 sc2 = v_f32_mov_dual_group_all_b(sc, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, sc);
        const float64 sc3 = v_f32_mov_dual_group_all_b(sc, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, sc);
        const bfloat128 ib[4] = {
            v_bf16_mov_dual_group_all_b(ia, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ia),
            v_bf16_mov_dual_group_all_b(ia, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ia),
            v_bf16_mov_dual_group_all_b(ia, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ia),
            v_bf16_mov_dual_group_all_b(ia, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ia),
        };
        const float64 scv[4] = {sc0, sc1, sc2, sc3};
#pragma nounroll
        for (int q = 0; q < 4; ++q) {
            const int vb = q << 4;
            const bfloat128 iv = ib[q];
            int5 co = {0, r + q, 0, 0, 0};
#pragma nounroll
            for (int p = 0; p < 8; ++p) {
                const bfloat128 a = v_bf16_mul_b(rqp_vlm[vb + (p << 1) + 0], iv);
                const bfloat128 b = v_bf16_mul_b(rqp_vlm[vb + (p << 1) + 1], iv);
                minifloat256 qv = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
                qv = v_convert_bf16_to_f8_b(b, 1, SW_CLIP_FP, qv);
                co[0] = p << 8;
                v_f8_st_tnsr(co, out_x_pad, qv);
            }
            co[0] = 2048;
            v_f8_st_tnsr(co, out_x_pad, *((const minifloat256*)&scv[q]));
        }
    }
#pragma loop_unroll(1)
    for (; r < r_end; ++r) {
        bfloat128 m0 = (bfloat128)(bf16)0.0f, m1 = (bfloat128)(bf16)0.0f;
        int5 ci = {0, r, 0, 0, 0};
#pragma nounroll
        for (int v = 0; v < 16; v += 2) {
            ci[0] = v << 7;       const bfloat128 a = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);
            ci[0] = (v + 1) << 7; const bfloat128 b = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);
            rqp_vlm[v + 0] = a; rqp_vlm[v + 1] = b;
            m0 = v_bf16_max_b(m0, v_bf16_abs_b(a)); m1 = v_bf16_max_b(m1, v_bf16_abs_b(b));
        }
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
        float64 P = v_f32_max_b(mf.v1, mf.v2);
        P = v_f32_max_b(P, v_f32_mov_dual_group_all_b(P, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, P));
        P = v_f32_max_b(P, v_f32_mov_dual_group_all_b(P, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, P));
        P = v_f32_max_b(P, v_f32_mov_group_b(P, DM_ALL_MASK, DM_SWAP_GRP, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c4, 0, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c2, 0, P));
        P = v_f32_max_b(P, v_f32_shuffle_b(P, c1, 0, P));
        const float64 sc = (P + 1e-8f) * (1.0f / 240.0f);
        const float64 iv = dm_rcp_2nr(sc);
        const bfloat128 ib = v_convert_f32_to_bf16_all_b((float64_pair_t){iv, iv});
        int5 co = {0, r, 0, 0, 0};
#pragma nounroll
        for (int p = 0; p < 8; ++p) {
            const bfloat128 a = v_bf16_mul_b(rqp_vlm[(p << 1) + 0], ib);
            const bfloat128 b = v_bf16_mul_b(rqp_vlm[(p << 1) + 1], ib);
            minifloat256 qv = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
            qv = v_convert_bf16_to_f8_b(b, 1, SW_CLIP_FP, qv);
            co[0] = p << 8; v_f8_st_tnsr(co, out_x_pad, qv);
        }
        co[0] = 2048; v_f8_st_tnsr(co, out_x_pad, *((const minifloat256*)&sc));
    }
}
#endif

// =================================================================================================
// KERNEL 14: qwen4_fp8_gather_pad — Embedded-Scale 2-Row Ping-Pong FP8 Gather Copy (ZERO scalar x_sc!)
// =================================================================================================
#if (Q4_FP8V2_KERNEL == 14)

__local__ int gpad_tok[32];

void main(tensor in_x_f8_pad,  // 0: [2304, max_tok] FP8_143 (HBM)
          tensor bin_meta,     // 1: [2+cap, max_bins] I32 (SRAM s_bm or HBM)
          tensor out_x_f8,     // 2: [2048, rh] FP8_143 (SRAM)
          tensor out_x_sc,     // 3: [rh] F32 (SRAM)
          int bin_start, int K, int cap) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int rh     = K * cap;
    const int r_beg  = start[1];
    const int r_end  = (end[1] < rh) ? end[1] : rh;
    if (r_beg >= r_end) return;
    cache_invalidate(SW_D);

    const minifloat256 zf8 = (minifloat256)0;
    const float64 zf32 = 0.0f;

    int row = r_beg, bi = 0;
    while (bi + 1 < K && (bi + 1) * cap <= row) ++bi;

#pragma nounroll
    while (row < r_end) {
        const int cur_b   = bin_start + bi;
        const int bin_lo  = bi * cap;
        const int bin_hi  = bin_lo + cap;
        const int seg_end = (r_end < bin_hi) ? r_end : bin_hi;
        int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
        if (cnt < 0) cnt = 0;
        if (cnt > cap) cnt = cap;
        const int val_end = (bin_lo + cnt < seg_end) ? (bin_lo + cnt) : seg_end;

        int r = row;
#pragma nounroll
        while (r < val_end) {
            const int n_blk = ((val_end - r) > 32) ? 32 : (val_end - r);
            __global__ int* mp = (__global__ int*)gen_addr((int5){2 + (r - bin_lo), cur_b, 0, 0, 0}, bin_meta);
            int pi = 0;
#pragma loop_unroll(1)
            for (; pi + 8 <= n_blk; pi += 8) {
                const int w0 = s_i32_ld_g_inc(&mp), w1 = s_i32_ld_g_inc(&mp);
                const int w2 = s_i32_ld_g_inc(&mp), w3 = s_i32_ld_g_inc(&mp);
                const int w4 = s_i32_ld_g_inc(&mp), w5 = s_i32_ld_g_inc(&mp);
                const int w6 = s_i32_ld_g_inc(&mp), w7 = s_i32_ld_g_inc(&mp);
                gpad_tok[pi + 0] = (w0 >= 0) ? (w0 & 0xffff) : 0; gpad_tok[pi + 1] = (w1 >= 0) ? (w1 & 0xffff) : 0;
                gpad_tok[pi + 2] = (w2 >= 0) ? (w2 & 0xffff) : 0; gpad_tok[pi + 3] = (w3 >= 0) ? (w3 & 0xffff) : 0;
                gpad_tok[pi + 4] = (w4 >= 0) ? (w4 & 0xffff) : 0; gpad_tok[pi + 5] = (w5 >= 0) ? (w5 & 0xffff) : 0;
                gpad_tok[pi + 6] = (w6 >= 0) ? (w6 & 0xffff) : 0; gpad_tok[pi + 7] = (w7 >= 0) ? (w7 & 0xffff) : 0;
            }
            while (pi < n_blk) {
                const int w = s_i32_ld_g_inc(&mp);
                gpad_tok[pi++] = (w >= 0) ? (w & 0xffff) : 0;
            }

            int5 c0 = {0, gpad_tok[0], 0, 0, 0};
            minifloat256 a0 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 256;
            minifloat256 a1 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 512;
            minifloat256 a2 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 768;
            minifloat256 a3 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 1024;
            minifloat256 a4 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 1280;
            minifloat256 a5 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 1536;
            minifloat256 a6 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 1792;
            minifloat256 a7 = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS); c0[0] = 2048;
            minifloat256 as = v_f8_ld_tnsr_b(c0, in_x_f8_pad, SW_L0CS);
#pragma loop_unroll(1)
            for (int i = 0; i + 1 < n_blk; ++i) {
                int5 c1 = {0, gpad_tok[i + 1], 0, 0, 0};
                minifloat256 b0 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 256;
                minifloat256 b1 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 512;
                minifloat256 b2 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 768;
                minifloat256 b3 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 1024;
                minifloat256 b4 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 1280;
                minifloat256 b5 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 1536;
                minifloat256 b6 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 1792;
                minifloat256 b7 = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS); c1[0] = 2048;
                minifloat256 bs = v_f8_ld_tnsr_b(c1, in_x_f8_pad, SW_L0CS);

                int5 d0 = {0, r + i, 0, 0, 0};
                v_f8_st_tnsr(d0, out_x_f8, a0); d0[0] = 256;  v_f8_st_tnsr(d0, out_x_f8, a1); d0[0] = 512;
                v_f8_st_tnsr(d0, out_x_f8, a2); d0[0] = 768;  v_f8_st_tnsr(d0, out_x_f8, a3); d0[0] = 1024;
                v_f8_st_tnsr(d0, out_x_f8, a4); d0[0] = 1280; v_f8_st_tnsr(d0, out_x_f8, a5); d0[0] = 1536;
                v_f8_st_tnsr(d0, out_x_f8, a6); d0[0] = 1792; v_f8_st_tnsr(d0, out_x_f8, a7);
                v_f32_st_tnsr_partial((int5){r + i, 0, 0, 0, 0}, out_x_sc, as_float64(as), 0, 0);
                a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4; a5 = b5; a6 = b6; a7 = b7; as = bs;
            }
            {
                int5 d0 = {0, r + n_blk - 1, 0, 0, 0};
                v_f8_st_tnsr(d0, out_x_f8, a0); d0[0] = 256;  v_f8_st_tnsr(d0, out_x_f8, a1); d0[0] = 512;
                v_f8_st_tnsr(d0, out_x_f8, a2); d0[0] = 768;  v_f8_st_tnsr(d0, out_x_f8, a3); d0[0] = 1024;
                v_f8_st_tnsr(d0, out_x_f8, a4); d0[0] = 1280; v_f8_st_tnsr(d0, out_x_f8, a5); d0[0] = 1536;
                v_f8_st_tnsr(d0, out_x_f8, a6); d0[0] = 1792; v_f8_st_tnsr(d0, out_x_f8, a7);
                v_f32_st_tnsr_partial((int5){r + n_blk - 1, 0, 0, 0, 0}, out_x_sc, as_float64(as), 0, 0);
            }
            r += n_blk;
        }
#pragma loop_unroll(1)
        for (; r < seg_end; ++r) {
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_x_sc, zf32, 0, 0);
            int5 d0 = {0, r, 0, 0, 0};
            for (int k = 0; k < 8; ++k) { d0[0] = k << 8; v_f8_st_tnsr(d0, out_x_f8, zf8); }
        }
        row = seg_end; ++bi;
    }
}
#endif
