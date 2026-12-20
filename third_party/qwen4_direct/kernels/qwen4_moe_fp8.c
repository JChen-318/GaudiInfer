// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 Native-FP8 MoE TPC-C Kernels (`bf16/kernels/qwen4_moe_fp8.c`)
//
// Compiled via `build_moe_fp8.py` with `-DQ4_FP8_KERNEL={1..6}` into 6 ultra-compact (<32 KiB L1I),
// LUT-free (`small_vlm = 0`, 80 KiB Large-VLM), `-Wall -Werror` Gaudi2 ELFs:
//   1: qwen4_fp8_deq_f8.o        — 24-TPC [128,128]-block FP8 -> Per-Expert uniform fp8_143 SRAM slab (1..4 experts)
//   2: qwen4_fp8_gather_quant.o  — 24-TPC Fused MoE Gather + Dynamic Per-Row BF16 -> fp8_143 Quantizer (Mode-5 ABI)
//   3: qwen4_fp8_swiglu_quant.o  — 24-TPC Fused gu Post-Rescale + Exact Deg-5/3-NR SwiGLU + Dynamic fp8_143 Quantizer
//   4: qwen4_fp8_dn_rescale.o    — 24-TPC In-Place dn Post-Rescale (`* h_sc[row] * smax_dn[slot]`)
//   5: qwen4_fp8_gemv_r1.o       — 24-TPC Direct [128,128]-block FP8 GEMV for R=1 Decode & MTP (all 8 experts in 1 call!)
//   6: qwen4_fp8_deq_bf16.o      — 24-TPC [128,128]-block FP8 -> Exact BF16 SRAM slab (zero-quant reference fallback)
//
// Self-contained per-expert weight pack layout (dim 0 fastest = K, row N = FP32 metadata):
//   experts_gate_up[e]: [K=2048, N+1=1025] FP8_143
//     rows 0..1023 : [1024, 2048] Gaudi2 fp8_143 (max 240, [0..511]=gate, [512..1023]=up)
//     row  1024    : bytes [0..511]=float32 scale[8,16], [512..515]=smax, [516..519]=inv_smax
//   experts_down[e]:    [K=512, N+1=2049] FP8_143
//     rows 0..2047 : [2048, 512] Gaudi2 fp8_143 (max 240)
//     row  2048    : bytes [0..255]=float32 scale[16,4], [256..259]=smax, [260..263]=inv_smax
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_FP8_KERNEL
#define Q4_FP8_KERNEL 1
#endif

// =================================================================================================
// Shared LUT-free FP8 Packing & Reduction Helpers
// =================================================================================================

#if (Q4_FP8_KERNEL == 2 || Q4_FP8_KERNEL == 3)
// Pack two linear bfloat128 vectors ([0..127], [128..255]) into one linear minifloat256 ([0..255]).
static inline minifloat256 fp8_pack_pair256(bfloat128 a, bfloat128 b) {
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

static inline float64 fp8_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}
#endif

// =================================================================================================
// KERNEL 1: qwen4_fp8_deq_f8 — 24-TPC [128,128]-block FP8 -> Per-Expert Uniform fp8_143 SRAM Slab
// =================================================================================================
#if (Q4_FP8_KERNEL == 1)

// For linear [K, N] weights (dim0=K), each 256B load spans 2 K-blocks: [0..127] (kb0) and [128..255] (kb1).
// v_convert_f8_to_bf16_all_b splits even bytes into v1 and odd bytes into v2:
//   - lanes 0..63  (DG0, DG1) of BOTH v1 & v2 belong strictly to [0..127] (scale r0f)
//   - lanes 64..127 (DG2, DG3) of BOTH v1 & v2 belong strictly to [128..255] (scale r1f)
// Multiplying both v1 and v2 by r_vec = [DG0..1: r0f, DG2..3: r1f] and re-interleaving with
// v_convert_bf16_to_f8_b(a, 0) + v_convert_bf16_to_f8_b(b, 1) restores EXACT linear [0..255] order!
#define Q4F8_DEQ_BODY_4(Q0, Q1, Q2, Q3, O0, O1, O2, O3) do {                                         \
    const bfloat128_pair_t _p0 = v_convert_f8_to_bf16_all_b((Q0));                                   \
    const bfloat128_pair_t _p1 = v_convert_f8_to_bf16_all_b((Q1));                                   \
    const bfloat128_pair_t _p2 = v_convert_f8_to_bf16_all_b((Q2));                                   \
    const bfloat128_pair_t _p3 = v_convert_f8_to_bf16_all_b((Q3));                                   \
    const bfloat128 _a0 = _p0.v1 * rv, _a1 = _p1.v1 * rv, _a2 = _p2.v1 * rv, _a3 = _p3.v1 * rv;      \
    const bfloat128 _b0 = _p0.v2 * rv, _b1 = _p1.v2 * rv, _b2 = _p2.v2 * rv, _b3 = _p3.v2 * rv;      \
    minifloat256 _t0 = v_convert_bf16_to_f8_b(_a0, 0, SW_CLIP_FP, (minifloat256)0);                  \
    minifloat256 _t1 = v_convert_bf16_to_f8_b(_a1, 0, SW_CLIP_FP, (minifloat256)0);                  \
    minifloat256 _t2 = v_convert_bf16_to_f8_b(_a2, 0, SW_CLIP_FP, (minifloat256)0);                  \
    minifloat256 _t3 = v_convert_bf16_to_f8_b(_a3, 0, SW_CLIP_FP, (minifloat256)0);                  \
    (O0) = v_convert_bf16_to_f8_b(_b0, 1, SW_CLIP_FP, _t0);                                          \
    (O1) = v_convert_bf16_to_f8_b(_b1, 1, SW_CLIP_FP, _t1);                                          \
    (O2) = v_convert_bf16_to_f8_b(_b2, 1, SW_CLIP_FP, _t2);                                          \
    (O3) = v_convert_bf16_to_f8_b(_b3, 1, SW_CLIP_FP, _t3);                                          \
} while (0)

#define Q4F8_DEQ_EXPERT_TILE(WTNSR) do {                                                             \
    const float smax   = s_f32_ld_g((__global__ float*)gen_addr((int5){smax_off, N, 0, 0, 0}, (WTNSR))); \
    const float inv_sm = s_f32_ld_g((__global__ float*)gen_addr((int5){smax_off + 4, N, 0, 0, 0}, (WTNSR))); \
    if (nb == 0 && kg == 0) {                                                                        \
        s_f32_st_g((__global__ float*)gen_addr((int5){slot_base + bi, 0, 0, 0, 0}, smax_out), smax); \
    }                                                                                                \
    const int sc_idx0 = (nb * KB + (kg << 1)) << 2;                                                  \
    const float r0f = s_f32_ld_g((__global__ float*)gen_addr((int5){sc_idx0,     N, 0, 0, 0}, (WTNSR))) * inv_sm; \
    const float r1f = s_f32_ld_g((__global__ float*)gen_addr((int5){sc_idx0 + 4, N, 0, 0, 0}, (WTNSR))) * inv_sm; \
    const bfloat128 r0_b = (bfloat128)(bf16)r0f;                                                     \
    const bfloat128 r1_b = (bfloat128)(bf16)r1f;                                                     \
    const bfloat128 rv = v_bf16_mov_dual_group_all_b(                                                \
        r1_b, DM_ALL_MASK, 0, 1, 2, 3,                                                               \
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, r0_b);    \
    int5 wc = {k0, n0, 0, 0, 0};                                                                     \
    int5 oc = {k0, n0, bi, 0, 0};                                                                    \
    minifloat256 q0 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS); wc[1] = n0 + 1;                          \
    minifloat256 q1 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS); wc[1] = n0 + 2;                          \
    minifloat256 q2 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS); wc[1] = n0 + 3;                          \
    minifloat256 q3 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS);                                          \
    _Pragma("nounroll")                                                                              \
    for (int ns = 0; ns < 124; ns += 4) {                                                            \
        minifloat256 o0, o1, o2, o3;                                                                 \
        Q4F8_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);                                             \
        wc[1] = n0 + ns + 4; q0 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS);                              \
        wc[1] = n0 + ns + 5; q1 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS);                              \
        wc[1] = n0 + ns + 6; q2 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS);                              \
        wc[1] = n0 + ns + 7; q3 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS);                              \
        oc[1] = n0 + ns + 0; v_f8_st_tnsr(oc, out_slab, o0);                                         \
        oc[1] = n0 + ns + 1; v_f8_st_tnsr(oc, out_slab, o1);                                         \
        oc[1] = n0 + ns + 2; v_f8_st_tnsr(oc, out_slab, o2);                                         \
        oc[1] = n0 + ns + 3; v_f8_st_tnsr(oc, out_slab, o3);                                         \
    }                                                                                                \
    minifloat256 o0, o1, o2, o3;                                                                     \
    Q4F8_DEQ_BODY_4(q0, q1, q2, q3, o0, o1, o2, o3);                                                 \
    oc[1] = n0 + 124; v_f8_st_tnsr(oc, out_slab, o0);                                                \
    oc[1] = n0 + 125; v_f8_st_tnsr(oc, out_slab, o1);                                                \
    oc[1] = n0 + 126; v_f8_st_tnsr(oc, out_slab, o2);                                                \
    oc[1] = n0 + 127; v_f8_st_tnsr(oc, out_slab, o3);                                                \
} while (0)

void main(tensor w0, tensor w1, tensor w2, tensor w3,
          tensor out_slab, tensor smax_out,
          int n_exp, int slot_base, int N, int K) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || n_exp <= 0) return;
    cache_invalidate(SW_D);

    const int NB = N >> 7;          // 8 (gu) or 16 (dn)
    const int KB = K >> 7;          // 16 (gu) or 4 (dn)
    const int KG = K >> 8;          // 8 (gu) or 2 (dn)
    const int tiles_per_exp = NB * KG;
    const int total_tiles   = n_exp * tiles_per_exp;
    const int smax_off      = (NB * KB) << 2;

    const int t_end = (end[1] < total_tiles) ? end[1] : total_tiles;
#pragma nounroll
    for (int t = start[1]; t < t_end; ++t) {
        const int bi  = t / tiles_per_exp;
        const int rem = t - bi * tiles_per_exp;
        const int nb  = rem / KG;
        const int kg  = rem - nb * KG;
        const int n0  = nb << 7;
        const int k0  = kg << 8;

        if (bi == 0)      { Q4F8_DEQ_EXPERT_TILE(w0); }
        else if (bi == 1) { Q4F8_DEQ_EXPERT_TILE(w1); }
        else if (bi == 2) { Q4F8_DEQ_EXPERT_TILE(w2); }
        else              { Q4F8_DEQ_EXPERT_TILE(w3); }
    }
}
#endif

// =================================================================================================
// KERNEL 2: qwen4_fp8_gather_quant — 0-Spill 1-IRF 4-Row Packed-DG + 24-TPC Balanced Valid Split!
// =================================================================================================
#if (Q4_FP8_KERNEL == 2)

__local__ int       ga_bcnt[16];
__local__ int       ga_bid[16];
__local__ int       ga_seg_cb[32];
__local__ int       ga_seg_rb[32];
__local__ int       ga_seg_lo[32];
__local__ int       ga_seg_len[32];
__local__ int       ga_tok[8];    // __local__ SLM: 8 preloaded tokens per octad!
__local__ bfloat128 ga_vlm[128];  // 32 KiB VLM: 8 rows x 16 BF16 vecs (40% of 80 KiB Large-VLM!)
__local__ bfloat128 ga_mx[8];     //  2 KiB VLM: 8 rows x per-lane abs-max
__local__ bfloat128 ga_inv[8];    //  2 KiB VLM: 8 rows x inv_b

static inline float64 ga_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

static inline bfloat128 ga_undef_bf16(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    bfloat128 u;
    return u;
#pragma clang diagnostic pop
}

#define GA_LOAD8(CI, TOK, C_BASE, V0, V1, V2, V3, V4, V5, V6, V7) do {                              \
    (CI)[1] = (TOK);                                                                                \
    (CI)[0] = (C_BASE) +   0; (V0) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 128; (V1) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 256; (V2) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 384; (V3) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 512; (V4) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 640; (V5) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 768; (V6) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
    (CI)[0] = (C_BASE) + 896; (V7) = v_bf16_ld_tnsr_b((CI), in_x, SW_L0CS);                         \
} while (0)

#define GA_STASH_MAX8(OFF, V0, V1, V2, V3, V4, V5, V6, V7, M_OUT) do {                              \
    ga_vlm[(OFF) + 0] = (V0); ga_vlm[(OFF) + 1] = (V1);                                             \
    ga_vlm[(OFF) + 2] = (V2); ga_vlm[(OFF) + 3] = (V3);                                             \
    ga_vlm[(OFF) + 4] = (V4); ga_vlm[(OFF) + 5] = (V5);                                             \
    ga_vlm[(OFF) + 6] = (V6); ga_vlm[(OFF) + 7] = (V7);                                             \
    const bfloat128 _m0 = v_bf16_max_b(v_bf16_abs_b((V0)), v_bf16_abs_b((V1)));                     \
    const bfloat128 _m1 = v_bf16_max_b(v_bf16_abs_b((V2)), v_bf16_abs_b((V3)));                     \
    const bfloat128 _m2 = v_bf16_max_b(v_bf16_abs_b((V4)), v_bf16_abs_b((V5)));                     \
    const bfloat128 _m3 = v_bf16_max_b(v_bf16_abs_b((V6)), v_bf16_abs_b((V7)));                     \
    (M_OUT) = v_bf16_max_b(v_bf16_max_b(_m0, _m1), v_bf16_max_b(_m2, _m3));                         \
} while (0)

#define GA_EMIT_PAIR_AT(CO, V_OFF, P_IDX, INV_B) do {                                               \
    const bfloat128 _pa = ga_vlm[(V_OFF) + 0] * (INV_B);                                            \
    const bfloat128 _pb = ga_vlm[(V_OFF) + 1] * (INV_B);                                            \
    minifloat256 _q = v_convert_bf16_to_f8_b(_pa, 0, SW_CLIP_FP, (minifloat256)0);                  \
    _q = v_convert_bf16_to_f8_b(_pb, 1, SW_CLIP_FP, _q);                                            \
    (CO)[0] = (P_IDX) << 8;                                                                         \
    v_f8_st_tnsr((CO), out_x_f8, _q);                                                               \
} while (0)

#define GA_EMIT_PAIR_NT(CO, P) do {                                                                 \
    const bfloat128 _pa = ga_vlm[((P) << 1) + 0] * inv_b;                                           \
    const bfloat128 _pb = ga_vlm[((P) << 1) + 1] * inv_b;                                           \
    minifloat256 _q = v_convert_bf16_to_f8_b(_pa, 0, SW_CLIP_FP, (minifloat256)0);                  \
    _q = v_convert_bf16_to_f8_b(_pb, 1, SW_CLIP_FP, _q);                                            \
    (CO)[0] = (P) << 8;                                                                             \
    v_f8_st_tnsr((CO), out_x_f8, _q);                                                               \
} while (0)

#define GA_EMIT_PAIR_LIN(CO, P) do {                                                                \
    const bfloat128 _pa = ga_vlm[((P) << 1) + 0] * inv_b;                                           \
    const bfloat128 _pb = ga_vlm[((P) << 1) + 1] * inv_b;                                           \
    (CO)[0] = (P) << 8;                                                                             \
    v_f8_st_tnsr((CO), out_x_f8, fp8_pack_pair256(_pa, _pb));                                       \
} while (0)

#define GA_PACK4_MAX(M0, M1, M2, M3, P_OUT) do {                                                    \
    const float64_pair_t _p0 = v_convert_bf16_to_f32_all_b((M0));                                   \
    const float64_pair_t _p1 = v_convert_bf16_to_f32_all_b((M1));                                   \
    const float64_pair_t _p2 = v_convert_bf16_to_f32_all_b((M2));                                   \
    const float64_pair_t _p3 = v_convert_bf16_to_f32_all_b((M3));                                   \
    float64 _f0 = v_f32_max_b(_p0.v1, _p0.v2), _f1 = v_f32_max_b(_p1.v1, _p1.v2);                   \
    float64 _f2 = v_f32_max_b(_p2.v1, _p2.v2), _f3 = v_f32_max_b(_p3.v1, _p3.v2);                   \
    float64 _u0 = v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ga_undef_f32()); \
    float64 _u1 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ga_undef_f32()); \
    float64 _u2 = v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ga_undef_f32()); \
    float64 _u3 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ga_undef_f32()); \
    _f0 = v_f32_max_b(_f0, _u0); _f1 = v_f32_max_b(_f1, _u1);                                       \
    _f2 = v_f32_max_b(_f2, _u2); _f3 = v_f32_max_b(_f3, _u3);                                       \
    _u0 = v_f32_mov_dual_group_all_b(_f0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ga_undef_f32());      \
    _u1 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ga_undef_f32());      \
    _u2 = v_f32_mov_dual_group_all_b(_f2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ga_undef_f32());      \
    _u3 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ga_undef_f32());      \
    _f0 = v_f32_max_b(_f0, _u0); _f1 = v_f32_max_b(_f1, _u1);                                       \
    _f2 = v_f32_max_b(_f2, _u2); _f3 = v_f32_max_b(_f3, _u3);                                       \
    const float64 _f01 = v_f32_mov_dual_group_all_b(_f1, DM_ALL_MASK, 0, 1, 2, 3,                   \
        SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1, _f0);                                              \
    const float64 _f23 = v_f32_mov_dual_group_all_b(_f3, DM_ALL_MASK, 0, 1, 2, 3,                   \
        SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f2);                                              \
    (P_OUT) = v_f32_mov_dual_group_all_b(_f23, DM_ALL_MASK, 0, 1, 2, 3,                             \
        SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3, _f01);   \
} while (0)

#define GA_STORE4_SC(SC_V, R_OUT) do {                                                              \
    const float64 _s1 = v_f32_mov_dual_group_all_b((SC_V), DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ga_undef_f32()); \
    const float64 _s2 = v_f32_mov_dual_group_all_b((SC_V), DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ga_undef_f32()); \
    const float64 _s3 = v_f32_mov_dual_group_all_b((SC_V), DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ga_undef_f32()); \
    float64 _spk = v_f32_sel_eq_i32_b(lid_i, (int64)1, _s1, (SC_V));                                \
    _spk = v_f32_sel_eq_i32_b(lid_i, (int64)2, _s2, _spk);                                          \
    _spk = v_f32_sel_eq_i32_b(lid_i, (int64)3, _s3, _spk);                                          \
    cs[0] = (R_OUT); v_f32_st_tnsr_partial(cs, out_x_sc, _spk, 3, 0);                               \
} while (0)

#define GA_RUN_FAST_QUAD(CUR_B, ROW_BASE, SLOT_BASE, N_RUN, S_DONE_OUT) do {                        \
    const int _noct = (N_RUN) & ~7;                                                                 \
    _Pragma("nounroll")                                                                             \
    for (int _s = 0; _s < _noct; _s += 8) {                                                         \
        const int _ro = (ROW_BASE) + _s;                                                            \
        const int _sb = 2 + (SLOT_BASE) + _s;                                                       \
        const int _rw0 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 0, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw1 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 1, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw2 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 2, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw3 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 3, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw4 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 4, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw5 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 5, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw6 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 6, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _rw7 = s_i32_ld_g((__global__ int*)gen_addr((int5){_sb + 7, (CUR_B), 0, 0, 0}, bin_meta)); \
        ga_tok[0] = (_rw0 >= 0) ? (_rw0 & 0xffff) : 0; ga_tok[1] = (_rw1 >= 0) ? (_rw1 & 0xffff) : 0; \
        ga_tok[2] = (_rw2 >= 0) ? (_rw2 & 0xffff) : 0; ga_tok[3] = (_rw3 >= 0) ? (_rw3 & 0xffff) : 0; \
        ga_tok[4] = (_rw4 >= 0) ? (_rw4 & 0xffff) : 0; ga_tok[5] = (_rw5 >= 0) ? (_rw5 & 0xffff) : 0; \
        ga_tok[6] = (_rw6 >= 0) ? (_rw6 & 0xffff) : 0; ga_tok[7] = (_rw7 >= 0) ? (_rw7 & 0xffff) : 0;   \
        _Pragma("nounroll")                                                                         \
        for (int _qi = 0; _qi < 8; ++_qi) {                                                         \
            const int _tok = ga_tok[_qi];                                                           \
            bfloat128 _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7;                                       \
            bfloat128 _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7;                                       \
            GA_LOAD8(ci, _tok,    0, _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7);                       \
            GA_LOAD8(ci, _tok, 1024, _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7);                       \
            const int _voff = _qi << 4;                                                             \
            bfloat128 _ma, _mb;                                                                     \
            GA_STASH_MAX8(_voff + 0, _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _ma);                  \
            GA_STASH_MAX8(_voff + 8, _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _mb);                  \
            ga_mx[_qi] = v_bf16_max_b(_ma, _mb);                                                    \
        }                                                                                           \
        float64 _P0, _P1;                                                                           \
        GA_PACK4_MAX(ga_mx[0], ga_mx[1], ga_mx[2], ga_mx[3], _P0);                                  \
        GA_PACK4_MAX(ga_mx[4], ga_mx[5], ga_mx[6], ga_mx[7], _P1);                                  \
        /* 2-way interleaved 16->1 reduction + 2-NR rcp on (P0, P1) for 8 rows at once! */          \
        const float64 _g0 = v_f32_mov_group_b(_P0, DM_ALL_MASK, DM_SWAP_GRP, ga_undef_f32());       \
        const float64 _g1 = v_f32_mov_group_b(_P1, DM_ALL_MASK, DM_SWAP_GRP, ga_undef_f32());       \
        _P0 = v_f32_max_b(_P0, _g0); _P1 = v_f32_max_b(_P1, _g1);                                   \
        const float64 _s40 = v_f32_shuffle_b(_P0, c4, 0, ga_undef_f32());                           \
        const float64 _s41 = v_f32_shuffle_b(_P1, c4, 0, ga_undef_f32());                           \
        _P0 = v_f32_max_b(_P0, _s40); _P1 = v_f32_max_b(_P1, _s41);                                 \
        const float64 _s20 = v_f32_shuffle_b(_P0, c2, 0, ga_undef_f32());                           \
        const float64 _s21 = v_f32_shuffle_b(_P1, c2, 0, ga_undef_f32());                           \
        _P0 = v_f32_max_b(_P0, _s20); _P1 = v_f32_max_b(_P1, _s21);                                 \
        const float64 _s10 = v_f32_shuffle_b(_P0, c1, 0, ga_undef_f32());                           \
        const float64 _s11 = v_f32_shuffle_b(_P1, c1, 0, ga_undef_f32());                           \
        _P0 = v_f32_max_b(_P0, _s10); _P1 = v_f32_max_b(_P1, _s11);                                 \
        const float64 _sc0 = (_P0 + 1e-8f) * (1.0f / 240.0f);                                       \
        const float64 _sc1 = (_P1 + 1e-8f) * (1.0f / 240.0f);                                       \
        const float64 _nv0 = -_sc0, _nv1 = -_sc1;                                                   \
        float64 _e0 = as_float64((int64)0x7ef311c3 - as_int64(_sc0));                               \
        float64 _e1 = as_float64((int64)0x7ef311c3 - as_int64(_sc1));                               \
        float64 _r0 = v_f32_mac_b(_nv0, _e0, (float64)2.0f);                                        \
        float64 _r1 = v_f32_mac_b(_nv1, _e1, (float64)2.0f);                                        \
        _e0 = _e0 * _r0; _e1 = _e1 * _r1;                                                           \
        _r0 = v_f32_mac_b(_nv0, _e0, (float64)2.0f);                                                \
        _r1 = v_f32_mac_b(_nv1, _e1, (float64)2.0f);                                                \
        _e0 = _e0 * _r0; _e1 = _e1 * _r1;                                                           \
        GA_STORE4_SC(_sc0, _ro + 0);                                                                \
        GA_STORE4_SC(_sc1, _ro + 4);                                                                \
        const bfloat128 _ia0 = v_convert_f32_to_bf16_all_b((float64_pair_t){_e0, _e0});             \
        const bfloat128 _ia1 = v_convert_f32_to_bf16_all_b((float64_pair_t){_e1, _e1});             \
        ga_inv[0] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[1] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[2] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[3] = v_bf16_mov_dual_group_all_b(_ia0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[4] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[5] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[6] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ga_undef_bf16()); \
        ga_inv[7] = v_bf16_mov_dual_group_all_b(_ia1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ga_undef_bf16()); \
        /* 4-Pair (8-vec) Interleaved Emit -> ZERO VPU NOPs! */                                     \
        _Pragma("nounroll")                                                                         \
        for (int _qi = 0; _qi < 8; ++_qi) {                                                         \
            const int _vb = _qi << 4;                                                               \
            co[1] = _ro + _qi;                                                                      \
            const bfloat128 _ib = ga_inv[_qi];                                                      \
            _Pragma("nounroll")                                                                     \
            for (int _h = 0; _h < 2; ++_h) {                                                        \
                const int _vo = _vb + (_h << 3);                                                    \
                const int _cb = _h << 10;                                                           \
                const bfloat128 _m0 = ga_vlm[_vo + 0] * _ib, _m1 = ga_vlm[_vo + 1] * _ib;           \
                const bfloat128 _m2 = ga_vlm[_vo + 2] * _ib, _m3 = ga_vlm[_vo + 3] * _ib;           \
                const bfloat128 _m4 = ga_vlm[_vo + 4] * _ib, _m5 = ga_vlm[_vo + 5] * _ib;           \
                const bfloat128 _m6 = ga_vlm[_vo + 6] * _ib, _m7 = ga_vlm[_vo + 7] * _ib;           \
                minifloat256 _q0 = v_convert_bf16_to_f8_b(_m0, 0, SW_CLIP_FP, (minifloat256)0);     \
                minifloat256 _q1 = v_convert_bf16_to_f8_b(_m2, 0, SW_CLIP_FP, (minifloat256)0);     \
                minifloat256 _q2 = v_convert_bf16_to_f8_b(_m4, 0, SW_CLIP_FP, (minifloat256)0);     \
                minifloat256 _q3 = v_convert_bf16_to_f8_b(_m6, 0, SW_CLIP_FP, (minifloat256)0);     \
                _q0 = v_convert_bf16_to_f8_b(_m1, 1, SW_CLIP_FP, _q0);                              \
                _q1 = v_convert_bf16_to_f8_b(_m3, 1, SW_CLIP_FP, _q1);                              \
                _q2 = v_convert_bf16_to_f8_b(_m5, 1, SW_CLIP_FP, _q2);                              \
                _q3 = v_convert_bf16_to_f8_b(_m7, 1, SW_CLIP_FP, _q3);                              \
                co[0] = _cb +   0; v_f8_st_tnsr(co, out_x_f8, _q0);                                 \
                co[0] = _cb + 256; v_f8_st_tnsr(co, out_x_f8, _q1);                                 \
                co[0] = _cb + 512; v_f8_st_tnsr(co, out_x_f8, _q2);                                 \
                co[0] = _cb + 768; v_f8_st_tnsr(co, out_x_f8, _q3);                                 \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    (S_DONE_OUT) = _noct;                                                                           \
} while (0)

#define GA_RUN_TAIL_ROWS(CUR_B, ROW_BASE, SLOT_BASE, S_BEG, N_RUN) do {                             \
    const int _cur_eid = (write_tok_slot && !j_in_bm)                                               \
        ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, (CUR_B), 0, 0, 0}, bin_meta)) : -1;        \
    _Pragma("nounroll")                                                                             \
    for (int _s = (S_BEG); _s < (N_RUN); ++_s) {                                                    \
        const int _r_idx   = (ROW_BASE) + _s;                                                       \
        const int _cur_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + (SLOT_BASE) + _s, (CUR_B), 0, 0, 0}, bin_meta)); \
        const int _cur_tok = (_cur_raw >= 0) ? (_cur_raw & 0xffff) : -1;                            \
        if (_cur_tok >= 0) {                                                                        \
            bfloat128 _mx_bf = (bfloat128)(bf16)0.0f;                                               \
            ci[1] = _cur_tok;                                                                       \
            _Pragma("nounroll")                                                                     \
            for (int _v = 0; _v < 16; _v += 2) {                                                    \
                ci[0] = (_v + 0) << 7; const bfloat128 _xa = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);   \
                ci[0] = (_v + 1) << 7; const bfloat128 _xb = v_bf16_ld_tnsr_b(ci, in_x, SW_L0CS);   \
                ga_vlm[_v + 0] = _xa; ga_vlm[_v + 1] = _xb;                                         \
                _mx_bf = v_bf16_max_b(_mx_bf, v_bf16_max_b(v_bf16_abs_b(_xa), v_bf16_abs_b(_xb)));  \
            }                                                                                       \
            const float64_pair_t _mxf = v_convert_bf16_to_f32_all_b(_mx_bf);                        \
            const float64 _mx64  = fp8_max64(v_f32_max_b(_mxf.v1, _mxf.v2), c4, c2, c1);            \
            const float64 _sc_v  = (_mx64 + 1e-8f) * (1.0f / 240.0f);                               \
            const float64 _inv_v = dm_rcp_2nr(_sc_v);                                               \
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){_inv_v, _inv_v});  \
            cs[0] = _r_idx; v_f32_st_tnsr_partial(cs, out_x_sc, _sc_v, 0, 0);                       \
            co[1] = _r_idx;                                                                         \
            if (nt_perm) {                                                                          \
                _Pragma("nounroll")                                                                 \
                for (int _p = 0; _p < 8; ++_p) { GA_EMIT_PAIR_NT(co, _p); }                         \
            } else {                                                                                \
                _Pragma("nounroll")                                                                 \
                for (int _p = 0; _p < 8; ++_p) { GA_EMIT_PAIR_LIN(co, _p); }                        \
            }                                                                                       \
            if (write_tok_slot) {                                                                   \
                int _mj = j_in_bm ? ((_cur_raw >> 16) & 7) : -1;                                    \
                if (!j_in_bm) {                                                                     \
                    _Pragma("nounroll")                                                             \
                    for (int _jj = 0; _jj < 8; ++_jj) {                                             \
                        if (s_i32_ld_g((__global__ int*)gen_addr((int5){_jj, _cur_tok, 0, 0, 0}, in_tidx)) == _cur_eid) { \
                            _mj = _jj; break;                                                       \
                        }                                                                           \
                    }                                                                               \
                }                                                                                   \
                if (_mj >= 0) {                                                                     \
                    v_i32_st_tnsr_partial((int5){_mj, _cur_tok, 0, 0, 0}, out_tslots, (int64)(slot_base + _r_idx), 0, 0); \
                }                                                                                   \
            }                                                                                       \
        } else {                                                                                    \
            cs[0] = _r_idx; v_f32_st_tnsr_partial(cs, out_x_sc, zf32, 0, 0);                        \
        }                                                                                           \
    }                                                                                               \
} while (0)

void main(tensor in_x,       // 0: [2048, R] BF16
          tensor in_bids,    // 1: [K] I32 (when flags & 8)
          tensor in_tidx,    // 2: [8, R] I32 (when flags & 32)
          tensor bin_meta,   // 3: [2 + cap, max_bins] I32
          tensor unused_bw,  // 4: [64] F32
          tensor out_x_f8,   // 5: [2048, K * cap] FP8_143
          tensor out_tslots, // 6: [8, R] I32 (when flags & 32)
          tensor out_x_sc,   // 7: [K * cap] F32
          int p0, int p1, int p2, int flags) {
    (void)unused_bw;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int b0             = p0;
    const int K              = p1;
    const int cap            = p2;
    const int use_bin_ids    = (flags >> 3) & 1;
    const int skip_zero_pad  = (flags >> 4) & 1;
    const int write_tok_slot = (flags >> 5) & 1;
    const int slot_base      = ((flags >> 6) & 1) ? (b0 * cap) : 0;
    const int j_in_bm        = (flags >> 7) & 1;
    const int nt_perm        = (flags >> 8) & 1;
    if (K <= 0 || cap <= 0) return;

    const int total   = K * cap;
    const int idx_beg = start[1];
    const int idx_end = (end[1] < total) ? end[1] : total;
    if (idx_beg >= idx_end) return;
    cache_invalidate(SW_D);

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
    const float64 zf32     = (float64)0.0f;

    int5 ci = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    int5 cs = {0, 0, 0, 0, 0};

    // Build disjoint valid-row segments (24-TPC balanced split when eligible, else contiguous)
    // and zero padded rows -> ONE single copy of GA_RUN_FAST_QUAD + GA_RUN_TAIL_ROWS (compact < 26 KiB .text)!
    int n_seg = 0;
    const int tid = (total >= 24) ? ((24 * idx_beg + 23) / total) : -1;
    const int is_bal24 = (nt_perm && !write_tok_slot && K <= 16 && tid >= 0 && tid < 24
                          && ((tid * total) / 24 == idx_beg) && (((tid + 1) * total) / 24 == idx_end));
    if (is_bal24) {
        int tot_val = 0, tot_pad = 0;
#pragma nounroll
        for (int bk = 0; bk < K; ++bk) {
            const int cb = use_bin_ids
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){bk, 0, 0, 0, 0}, in_bids))
                : (b0 + bk);
            int c = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cb, 0, 0, 0}, bin_meta));
            if (c < 0) c = 0;
            if (c > cap) c = cap;
            ga_bid[bk]  = cb;
            ga_bcnt[bk] = c;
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
#pragma nounroll
            for (int bk = 0; bk < K; ++bk) {
                const int cnt = ga_bcnt[bk];
                const int lo  = (v_beg > v_off) ? (v_beg - v_off) : 0;
                const int hi  = (v_end < v_off + cnt) ? (v_end - v_off) : cnt;
                v_off += cnt;
                if (lo < hi) {
                    ga_seg_cb[n_seg]  = ga_bid[bk];
                    ga_seg_rb[n_seg]  = bk * cap + lo;
                    ga_seg_lo[n_seg]  = lo;
                    ga_seg_len[n_seg] = hi - lo;
                    ++n_seg;
                }
            }
        }
        const int p_beg = (tid * tot_pad) / 24;
        const int p_end = ((tid + 1) * tot_pad) / 24;
        if (p_beg < p_end) {
            int p_off = 0;
#pragma nounroll
            for (int bk = 0; bk < K; ++bk) {
                const int cnt = ga_bcnt[bk];
                const int pad = cap - cnt;
                const int lo  = (p_beg > p_off) ? (p_beg - p_off) : 0;
                const int hi  = (p_end < p_off + pad) ? (p_end - p_off) : pad;
                p_off += pad;
                if (lo < hi) {
                    const int rbase = bk * cap + cnt + lo;
                    const int n_p   = hi - lo;
#pragma nounroll
                    for (int p = 0; p < n_p; ++p) {
                        const int pidx = rbase + p;
                        cs[0] = pidx; v_f32_st_tnsr_partial(cs, out_x_sc, zf32, 0, 0);
                        if (!skip_zero_pad) {
                            co[1] = pidx;
#pragma nounroll
                            for (int c = 0; c < 2048; c += 256) {
                                co[0] = c; v_f8_st_tnsr(co, out_x_f8, zf8);
                            }
                        }
                    }
                }
            }
        }
    } else {
        int k = 0, slot = idx_beg;
        if ((cap & (cap - 1)) == 0) {
            int sh = 0, tmp = cap;
            while (tmp > 1) { tmp >>= 1; ++sh; }
            k = idx_beg >> sh;
            slot = idx_beg & (cap - 1);
        } else {
#pragma nounroll
            for (; slot >= cap; slot -= cap) ++k;
        }
        int cached_k = -1, cur_b = 0, cur_cnt = 0;
#pragma nounroll
        for (int idx = idx_beg; idx < idx_end; ) {
            if (k != cached_k) {
                cached_k = k;
                cur_b = use_bin_ids
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){k, 0, 0, 0, 0}, in_bids))
                    : (b0 + k);
                cur_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
            }
            if (slot >= cur_cnt) {
                const int rem_bin = cap - slot;
                const int rem_it  = idx_end - idx;
                const int n_pad   = (rem_bin < rem_it) ? rem_bin : rem_it;
#pragma nounroll
                for (int p = 0; p < n_pad; ++p) {
                    const int pidx = idx + p;
                    cs[0] = pidx; v_f32_st_tnsr_partial(cs, out_x_sc, zf32, 0, 0);
                    if (!skip_zero_pad) {
                        co[1] = pidx;
#pragma nounroll
                        for (int c = 0; c < 2048; c += 256) {
                            co[0] = c; v_f8_st_tnsr(co, out_x_f8, zf8);
                        }
                    }
                }
                idx += n_pad; slot += n_pad;
                if (slot >= cap) { slot -= cap; ++k; }
                continue;
            }
            const int rem_val = cur_cnt - slot;
            const int rem_it  = idx_end - idx;
            const int n_run   = (rem_val < rem_it) ? rem_val : rem_it;
            if (n_seg < 32) {
                ga_seg_cb[n_seg]  = cur_b;
                ga_seg_rb[n_seg]  = idx;
                ga_seg_lo[n_seg]  = slot;
                ga_seg_len[n_seg] = n_run;
                ++n_seg;
            }
            idx += n_run; slot += n_run;
            if (slot >= cap) { slot -= cap; ++k; }
        }
    }
#pragma nounroll
    for (int si = 0; si < n_seg; ++si) {
        const int cur_b = ga_seg_cb[si];
        const int rbase = ga_seg_rb[si];
        const int lo    = ga_seg_lo[si];
        const int n_run = ga_seg_len[si];
        int s_done = 0;
        if (nt_perm && !write_tok_slot && n_run >= 8) {
            GA_RUN_FAST_QUAD(cur_b, rbase, lo, n_run, s_done);
        }
        if (s_done < n_run) {
            GA_RUN_TAIL_ROWS(cur_b, rbase, lo, s_done, n_run);
        }
    }
}
#endif

// =================================================================================================
// KERNEL 3: qwen4_fp8_swiglu_quant — Fused gu Rescale + Exact Deg-5/3-NR SwiGLU + fp8_143 Quant
// =================================================================================================
#if (Q4_FP8_KERNEL == 3)

static inline float128 fp8_sigmoid_x2(float128 zc) {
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

void main(tensor in_gu,    // 0: [1024, rows] BF16 ([0..511]=gate, [512..1023]=up)
          tensor in_x_sc,  // 1: [rows] F32
          tensor in_smax,  // 2: [256] F32 (smax_gu per slot)
          tensor out_h_f8, // 3: [512, rows] FP8_143
          tensor out_h_sc, // 4: [rows] F32
          int cap, int slot_base, int rows, int flags) {
    (void)flags;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int m_end  = (end[1] < rows) ? end[1] : rows;
    if (start[1] >= m_end || cap <= 0) return;
    cache_invalidate(SW_D);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);
    const minifloat256 zf8 = (minifloat256)0;

    // Zero-udiv initial (k, sub)
    int k = 0, sub = start[1];
    if ((cap & (cap - 1)) == 0) {
        int sh = 0, tmp = cap;
        while (tmp > 1) { tmp >>= 1; ++sh; }
        k = start[1] >> sh;
        sub = start[1] & (cap - 1);
    } else {
#pragma nounroll
        while (sub >= cap) { sub -= cap; ++k; }
    }

    int cached_k = -1;
    float w_sc = 1.0f;

#pragma nounroll
    for (int m = start[1]; m < m_end; ++m) {
        if (k != cached_k) {
            cached_k = k;
            w_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){slot_base + k, 0, 0, 0, 0}, in_smax));
        }
        const float x_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, in_x_sc));
        if (x_sc == 0.0f) {
            s_f32_st_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, out_h_sc), 0.0f);
            v_f8_st_tnsr((int5){0,   m, 0, 0, 0}, out_h_f8, zf8);
            v_f8_st_tnsr((int5){256, m, 0, 0, 0}, out_h_f8, zf8);
            if (++sub == cap) { sub = 0; ++k; }
            continue;
        }

        const float64 sc_v = (float64)(x_sc * w_sc);

        // Compute all 512 channels in exact FP32 (4 x float128)
        const float128 g0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 g1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 g2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){256, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 g3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){384, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);

        const float128 s0 = fp8_sigmoid_x2(g0);
        const float128 s1 = fp8_sigmoid_x2(g1);
        const float128 s2 = fp8_sigmoid_x2(g2);
        const float128 s3 = fp8_sigmoid_x2(g3);

        const float128 u0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 u1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){640, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 u2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){768, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);
        const float128 u3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){896, m, 0, 0, 0}, in_gu, SW_L0CS)), sc_v, sc_v);

        const float128 h0 = v_f32_mul_x2_b(v_f32_mul_x2_b(g0, s0.v1, s0.v2), u0.v1, u0.v2);
        const float128 h1 = v_f32_mul_x2_b(v_f32_mul_x2_b(g1, s1.v1, s1.v2), u1.v1, u1.v2);
        const float128 h2 = v_f32_mul_x2_b(v_f32_mul_x2_b(g2, s2.v1, s2.v2), u2.v1, u2.v2);
        const float128 h3 = v_f32_mul_x2_b(v_f32_mul_x2_b(g3, s3.v1, s3.v2), u3.v1, u3.v2);

        float64 mx = v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2));
        mx = v_f32_max_b(mx, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
        mx = v_f32_max_b(mx, v_f32_max_b(v_f32_abs_b(h2.v1), v_f32_abs_b(h2.v2)));
        mx = v_f32_max_b(mx, v_f32_max_b(v_f32_abs_b(h3.v1), v_f32_abs_b(h3.v2)));
        mx = fp8_max64(mx, c4, c2, c1);

        const float64 h_sc = (mx + 1e-8f) * (1.0f / 240.0f);
        const float64 inv_h = dm_rcp(h_sc);
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, out_h_sc, h_sc, 0, 0);

        const bfloat128 b0 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h0, inv_h, inv_h));
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h1, inv_h, inv_h));
        const bfloat128 b2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h2, inv_h, inv_h));
        const bfloat128 b3 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(h3, inv_h, inv_h));

        v_f8_st_tnsr((int5){0,   m, 0, 0, 0}, out_h_f8, fp8_pack_pair256(b0, b1));
        v_f8_st_tnsr((int5){256, m, 0, 0, 0}, out_h_f8, fp8_pack_pair256(b2, b3));

        if (++sub == cap) { sub = 0; ++k; }
    }
}
#endif

// =================================================================================================
// KERNEL 4: qwen4_fp8_dn_rescale — 24-TPC In-Place MME dn Post-Rescale (`* h_sc * smax_dn`)
// =================================================================================================
#if (Q4_FP8_KERNEL == 4)

void main(tensor in_dn,    // 0: [2048, rows] BF16
          tensor in_h_sc,  // 1: [rows] F32
          tensor in_smax,  // 2: [256] F32 (smax_dn per slot)
          tensor out_dn,   // 3: [2048, rows] BF16 (may alias in_dn!)
          int cap, int slot_base, int rows, int flags) {
    (void)flags;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int m_end  = (end[1] < rows) ? end[1] : rows;
    if (start[1] >= m_end || cap <= 0) return;
    cache_invalidate(SW_D);

    int k = 0, sub = start[1];
    if ((cap & (cap - 1)) == 0) {
        int sh = 0, tmp = cap;
        while (tmp > 1) { tmp >>= 1; ++sh; }
        k = start[1] >> sh;
        sub = start[1] & (cap - 1);
    } else {
#pragma nounroll
        while (sub >= cap) { sub -= cap; ++k; }
    }

    int cached_k = -1;
    float w_sc = 1.0f;

#pragma nounroll
    for (int m = start[1]; m < m_end; ++m) {
        if (k != cached_k) {
            cached_k = k;
            w_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){slot_base + k, 0, 0, 0, 0}, in_smax));
        }
        const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, in_h_sc));
        if (h_sc == 0.0f) {
            if (++sub == cap) { sub = 0; ++k; }
            continue;
        }
        const float64 sc_v = (float64)(h_sc * w_sc);

#pragma nounroll
        for (int c = 0; c < 2048; c += 512) {
            const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){c + 0,   m, 0, 0, 0}, in_dn, SW_L0CS);
            const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, in_dn, SW_L0CS);
            const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){c + 256, m, 0, 0, 0}, in_dn, SW_L0CS);
            const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){c + 384, m, 0, 0, 0}, in_dn, SW_L0CS);
            const float128 f0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(d0), sc_v, sc_v);
            const float128 f1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(d1), sc_v, sc_v);
            const float128 f2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(d2), sc_v, sc_v);
            const float128 f3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(d3), sc_v, sc_v);
            v_bf16_st_tnsr((int5){c + 0,   m, 0, 0, 0}, out_dn, v_convert_f32_to_bf16_all_b(f0));
            v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out_dn, v_convert_f32_to_bf16_all_b(f1));
            v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out_dn, v_convert_f32_to_bf16_all_b(f2));
            v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out_dn, v_convert_f32_to_bf16_all_b(f3));
        }

        if (++sub == cap) { sub = 0; ++k; }
    }
}
#endif

// =================================================================================================
// KERNEL 5: qwen4_fp8_gemv_r1 — 24-TPC Direct [128,128]-Block FP8 GEMV for R=1 Decode & MTP!
// =================================================================================================
#if (Q4_FP8_KERNEL == 5)

__local__ bfloat128 gemv_x_vlm[16];  // up to K=2048 -> 16 x 128 BF16 = 4 KiB VLM

// 4-row -> 1 Dual-Group Reduction Packer + 16-lane reduce -> lanes {0, 16, 32, 48} hold 4 exact FP32 sums!
static inline float64 fp8_pack_reduce4(float64 s0, float64 s1, float64 s2, float64 s3, uint64 l8) {
    const float64 a = v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), s0);
    const float64 b = v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), s1);
    const float64 c = v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), s2);
    const float64 d = v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), s3);
    const float128 p = v_f32_add_x2_b((float128){a, c}, b, d);
    const float64 e = v_f32_mov_dual_group_all_b(p.v2, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), p.v1);
    const float64 f = v_f32_mov_dual_group_all_b(p.v1, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), p.v2);
    float64 q = e + f;
    q += v_f32_mov_group_b(q, DM_ALL_MASK, DM_SWAP_GRP, q);
#pragma nounroll
    for (int bit = 4; bit >= 1; bit >>= 1) {
        const uint64 cu = ((l8 ^ (unsigned int)bit) | 0x80u) * 0x01010101u;
        q += v_f32_shuffle_b(q, *((const uchar256*)&cu), 0, q);
    }
    return q;
}

#define Q4F8_GEMV_4ROWS(WTNSR) do {                                                                  \
    float128 acc0 = {0.0f, 0.0f}, acc1 = {0.0f, 0.0f}, acc2 = {0.0f, 0.0f}, acc3 = {0.0f, 0.0f};     \
    _Pragma("nounroll")                                                                              \
    for (int kb = 0; kb < KB; ++kb) {                                                                \
        const int k0 = kb << 7;                                                                      \
        const float scf = s_f32_ld_g((__global__ float*)gen_addr((int5){(nb * KB + kb) << 2, N, 0, 0, 0}, (WTNSR))); \
        const float64 scv = (float64)scf;                                                            \
        const bfloat128 xv = gemv_x_vlm[kb];                                                         \
        const minifloat256 p0 = v_f8_ld_tnsr_b((int5){k0, n + 0, 0, 0, 0}, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        const minifloat256 p1 = v_f8_ld_tnsr_b((int5){k0, n + 1, 0, 0, 0}, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        const minifloat256 p2 = v_f8_ld_tnsr_b((int5){k0, n + 2, 0, 0, 0}, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        const minifloat256 p3 = v_f8_ld_tnsr_b((int5){k0, n + 3, 0, 0, 0}, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        const float128 m0 = v_bf16_mul_acc32_b(v_convert_f8_to_bf16_b(p0), xv, 0);                   \
        const float128 m1 = v_bf16_mul_acc32_b(v_convert_f8_to_bf16_b(p1), xv, 0);                   \
        const float128 m2 = v_bf16_mul_acc32_b(v_convert_f8_to_bf16_b(p2), xv, 0);                   \
        const float128 m3 = v_bf16_mul_acc32_b(v_convert_f8_to_bf16_b(p3), xv, 0);                   \
        acc0 = v_f32_mac_x2_b(m0, scv, scv, acc0, 0);                                                \
        acc1 = v_f32_mac_x2_b(m1, scv, scv, acc1, 0);                                                \
        acc2 = v_f32_mac_x2_b(m2, scv, scv, acc2, 0);                                                \
        acc3 = v_f32_mac_x2_b(m3, scv, scv, acc3, 0);                                                \
    }                                                                                                \
    const float64 q = fp8_pack_reduce4(acc0.v1 + acc0.v2, acc1.v1 + acc1.v2,                         \
                                       acc2.v1 + acc2.v2, acc3.v1 + acc3.v2, l8);                    \
    const float64 q1 = v_f32_mov_dual_group_all_b(q, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, q);         \
    const float64 q2 = v_f32_mov_dual_group_all_b(q, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, q);         \
    const float64 q3 = v_f32_mov_dual_group_all_b(q, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, q);         \
    float64 pk = v_f32_sel_eq_i32_b(lid_i, (int64)1, q1, q);                                         \
    pk = v_f32_sel_eq_i32_b(lid_i, (int64)2, q2, pk);                                                \
    pk = v_f32_sel_eq_i32_b(lid_i, (int64)3, q3, pk);                                                \
    const bfloat128 bf4 = convert_float128_to_bfloat128((float128){pk, pk}, SW_LINEAR);              \
    v_bf16_st_tnsr_partial((int5){n, ei, 0, 0, 0}, out_y, bf4, 3, 0);                                \
} while (0)

void main(tensor w0, tensor w1, tensor w2, tensor w3,
          tensor w4, tensor w5, tensor w6, tensor w7,
          tensor in_x,  // 8: [K, 1] BF16 (mode==0 gu) or [K, 8] BF16 (mode==1 dn)
          tensor out_y, // 9: [N, 8] BF16
          int N, int K, int mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int KB    = K >> 7;        // 16 (gu) or 4 (dn)
    const int NHB   = N >> 6;        // 64-row half-blocks per expert: 16 (gu) or 32 (dn)
    const int total = 8 * NHB;       // 128 (gu) or 256 (dn) across 24 TPCs!
    const int t_end = (end[1] < total) ? end[1] : total;
    const uint64 lid_u = read_lane_id_4b_b();
    const uint64 l8    = lid_u & 7u;
    const int64  lid_i = (int64)lid_u;

    int cached_xrow = -1;
#pragma nounroll
    for (int t = start[1]; t < t_end; ++t) {
        const int ei   = t / NHB;
        const int hb   = t - ei * NHB;
        const int nb   = hb >> 1;
        const int n0   = hb << 6;
        const int xrow = mode ? ei : 0;

        if (xrow != cached_xrow) {
            cached_xrow = xrow;
#pragma nounroll
            for (int kb = 0; kb < KB; ++kb) {
                gemv_x_vlm[kb] = v_bf16_ld_tnsr_b((int5){kb << 7, xrow, 0, 0, 0}, in_x, SW_L0CS);
            }
        }

#pragma nounroll
        for (int n = n0; n < n0 + 64; n += 4) {
            if (ei == 0)      { Q4F8_GEMV_4ROWS(w0); }
            else if (ei == 1) { Q4F8_GEMV_4ROWS(w1); }
            else if (ei == 2) { Q4F8_GEMV_4ROWS(w2); }
            else if (ei == 3) { Q4F8_GEMV_4ROWS(w3); }
            else if (ei == 4) { Q4F8_GEMV_4ROWS(w4); }
            else if (ei == 5) { Q4F8_GEMV_4ROWS(w5); }
            else if (ei == 6) { Q4F8_GEMV_4ROWS(w6); }
            else              { Q4F8_GEMV_4ROWS(w7); }
        }
    }
}
#endif

// =================================================================================================
// KERNEL 6: qwen4_fp8_deq_bf16 — 24-TPC [128,128]-block FP8 -> Exact BF16 SRAM Slab (Parity Ref!)
// =================================================================================================
#if (Q4_FP8_KERNEL == 6)

#define Q4F8_DEQ_BF16_TILE(WTNSR) do {                                                               \
    const float sf = s_f32_ld_g((__global__ float*)gen_addr((int5){(nb * KB + kb) << 2, N, 0, 0, 0}, (WTNSR))); \
    const bfloat128 sv = (bfloat128)(bf16)sf;                                                        \
    int5 wc = {k0, n0, 0, 0, 0};                                                                     \
    int5 oc = {k0, n0, bi, 0, 0};                                                                    \
    _Pragma("nounroll")                                                                              \
    for (int ns = 0; ns < 128; ns += 4) {                                                            \
        wc[1] = n0 + ns + 0; const minifloat256 p0 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        wc[1] = n0 + ns + 1; const minifloat256 p1 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        wc[1] = n0 + ns + 2; const minifloat256 p2 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        wc[1] = n0 + ns + 3; const minifloat256 p3 = v_f8_ld_tnsr_b(wc, (WTNSR), SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16); \
        oc[1] = n0 + ns + 0; v_bf16_st_tnsr(oc, out_slab, v_convert_f8_to_bf16_b(p0) * sv);          \
        oc[1] = n0 + ns + 1; v_bf16_st_tnsr(oc, out_slab, v_convert_f8_to_bf16_b(p1) * sv);          \
        oc[1] = n0 + ns + 2; v_bf16_st_tnsr(oc, out_slab, v_convert_f8_to_bf16_b(p2) * sv);          \
        oc[1] = n0 + ns + 3; v_bf16_st_tnsr(oc, out_slab, v_convert_f8_to_bf16_b(p3) * sv);          \
    }                                                                                                \
} while (0)

void main(tensor w0, tensor w1, tensor w2, tensor w3,
          tensor out_slab,
          int n_exp, int N, int K) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || n_exp <= 0) return;
    cache_invalidate(SW_D);

    const int NB = N >> 7;
    const int KB = K >> 7;
    const int tiles_per_exp = NB * KB;
    const int total_tiles   = n_exp * tiles_per_exp;
    const int t_end = (end[1] < total_tiles) ? end[1] : total_tiles;

#pragma nounroll
    for (int t = start[1]; t < t_end; ++t) {
        const int bi  = t / tiles_per_exp;
        const int rem = t - bi * tiles_per_exp;
        const int nb  = rem / KB;
        const int kb  = rem - nb * KB;
        const int n0  = nb << 7;
        const int k0  = kb << 7;

        if (bi == 0)      { Q4F8_DEQ_BF16_TILE(w0); }
        else if (bi == 1) { Q4F8_DEQ_BF16_TILE(w1); }
        else if (bi == 2) { Q4F8_DEQ_BF16_TILE(w2); }
        else              { Q4F8_DEQ_BF16_TILE(w3); }
    }
}
#endif
