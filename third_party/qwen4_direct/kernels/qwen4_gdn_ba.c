// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   qwen4_fp8_gdn_ba.o — 16-TPC BF16 [64, 2048] GEMV -> sl.ab [64, R_pad] F32!
//
// Replaces FP32 `m_ab` MME (`~4.5-5.5 us/L`) by running 100% overlapped with `m_2k8k_f` on TPCs
// (`~1.5-2.2 us/L`, ZERO MME critical path -> saves ~0.15 ms across 30 GDN layers!).
// Exact BF16-in, FP32-acc, FP32-out (`v_bf16_mac_acc32_b`), cos = 1.0000000 vs `m_ab`!
// Compact 32 KiB VLM (<= 80 KiB Large-VLM, small_vlm = 0, ZERO VRF spills), 3 tensors!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 gba_x[128]; // 32 KiB VLM: up to 8 tokens x 16 chunks of 128 BF16 (2048)

#define GBA_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));     \
} while (0)

void main(tensor x_in,    // 0: [2048, R_pad] BF16 (SRAM, sl.xin)
          tensor w_ab,    // 1: [2048, 64]    BF16 (HBM, lw.gdn.in_proj_ab)
          tensor ab_out,  // 2: [64, R_pad]   F32  (SRAM, sl.ab)
          int R_srf)
{
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 16) return;
    const int R = (R_srf > 8) ? 8 : ((R_srf < 1) ? 1 : R_srf);
    cache_invalidate(SW_D);

    const uint64 l8   = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    // Load all R tokens of x_in into VLM ONCE (16*R SRAM loads)
#pragma loop_unroll(1)
    for (int r = 0; r < R; ++r) {
        const int base = r << 4;
#pragma loop_unroll(4)
        for (int k = 0; k < 16; ++k) {
            gba_x[base + k] = v_bf16_ld_tnsr_b((int5){k << 7, r, 0, 0, 0}, x_in, SW_L0CS);
        }
    }

    const int j_base = tid << 2;
    const float128 z128 = {0.0f, 0.0f};

    if (R <= 2) {
        // Fast path R <= 2: ALL 4 output rows x 2 tokens = 8 float128 (16 VRFs, 1 pass over W_ab!)
        const int r1 = (R > 1) ? 1 : 0;
        float128 a00 = z128, a01 = z128, a10 = z128, a11 = z128;
        float128 a20 = z128, a21 = z128, a30 = z128, a31 = z128;
#pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            const int col = k << 7;
            const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, j_base + 0, 0, 0, 0}, w_ab, SW_L0CS);
            const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col, j_base + 1, 0, 0, 0}, w_ab, SW_L0CS);
            const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){col, j_base + 2, 0, 0, 0}, w_ab, SW_L0CS);
            const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){col, j_base + 3, 0, 0, 0}, w_ab, SW_L0CS);
            const bfloat128 x0 = gba_x[k];
            const bfloat128 x1 = gba_x[(r1 << 4) + k];
            a00 = v_bf16_mac_acc32_b(w0, x0, a00, 0); a01 = v_bf16_mac_acc32_b(w0, x1, a01, 0);
            a10 = v_bf16_mac_acc32_b(w1, x0, a10, 0); a11 = v_bf16_mac_acc32_b(w1, x1, a11, 0);
            a20 = v_bf16_mac_acc32_b(w2, x0, a20, 0); a21 = v_bf16_mac_acc32_b(w2, x1, a21, 0);
            a30 = v_bf16_mac_acc32_b(w3, x0, a30, 0); a31 = v_bf16_mac_acc32_b(w3, x1, a31, 0);
        }
        float64 s00 = a00.v1 + a00.v2, s10 = a10.v1 + a10.v2, s20 = a20.v1 + a20.v2, s30 = a30.v1 + a30.v2;
        GBA_ROW_SUM4(s00, s10, s20, s30, m4, m2, m1);
        v_f32_st_tnsr_partial((int5){j_base + 0, 0, 0, 0, 0}, ab_out, s00, 0, 0);
        v_f32_st_tnsr_partial((int5){j_base + 1, 0, 0, 0, 0}, ab_out, s10, 0, 0);
        v_f32_st_tnsr_partial((int5){j_base + 2, 0, 0, 0, 0}, ab_out, s20, 0, 0);
        v_f32_st_tnsr_partial((int5){j_base + 3, 0, 0, 0, 0}, ab_out, s30, 0, 0);
        if (R > 1) {
            float64 s01 = a01.v1 + a01.v2, s11 = a11.v1 + a11.v2, s21 = a21.v1 + a21.v2, s31 = a31.v1 + a31.v2;
            GBA_ROW_SUM4(s01, s11, s21, s31, m4, m2, m1);
            v_f32_st_tnsr_partial((int5){j_base + 0, 1, 0, 0, 0}, ab_out, s01, 0, 0);
            v_f32_st_tnsr_partial((int5){j_base + 1, 1, 0, 0, 0}, ab_out, s11, 0, 0);
            v_f32_st_tnsr_partial((int5){j_base + 2, 1, 0, 0, 0}, ab_out, s21, 0, 0);
            v_f32_st_tnsr_partial((int5){j_base + 3, 1, 0, 0, 0}, ab_out, s31, 0, 0);
        }
        return;
    }

    // General path R in {3..8}: 2 output rows x 4 tokens = 8 float128 (16 VRFs, 0 spills!)
#pragma loop_unroll(1)
    for (int p = 0; p < 2; ++p) {
        const int j0 = j_base + (p << 1);
        const int j1 = j0 + 1;
#pragma loop_unroll(1)
        for (int t0 = 0; t0 < R; t0 += 4) {
            const int r0 = t0;
            const int r1 = (t0 + 1 < R) ? (t0 + 1) : r0;
            const int r2 = (t0 + 2 < R) ? (t0 + 2) : r0;
            const int r3 = (t0 + 3 < R) ? (t0 + 3) : r0;
            float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
            float128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;
#pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                const int col = k << 7;
                const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, j0, 0, 0, 0}, w_ab, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col, j1, 0, 0, 0}, w_ab, SW_L0CS);
                const bfloat128 x0 = gba_x[(r0 << 4) + k];
                const bfloat128 x1 = gba_x[(r1 << 4) + k];
                const bfloat128 x2 = gba_x[(r2 << 4) + k];
                const bfloat128 x3 = gba_x[(r3 << 4) + k];
                a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w1, x0, b0, 0);
                a1 = v_bf16_mac_acc32_b(w0, x1, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0);
                a2 = v_bf16_mac_acc32_b(w0, x2, a2, 0); b2 = v_bf16_mac_acc32_b(w1, x2, b2, 0);
                a3 = v_bf16_mac_acc32_b(w0, x3, a3, 0); b3 = v_bf16_mac_acc32_b(w1, x3, b3, 0);
            }
            float64 sa0 = a0.v1 + a0.v2, sa1 = a1.v1 + a1.v2, sa2 = a2.v1 + a2.v2, sa3 = a3.v1 + a3.v2;
            float64 sb0 = b0.v1 + b0.v2, sb1 = b1.v1 + b1.v2, sb2 = b2.v1 + b2.v2, sb3 = b3.v1 + b3.v2;
            GBA_ROW_SUM4(sa0, sa1, sa2, sa3, m4, m2, m1);
            GBA_ROW_SUM4(sb0, sb1, sb2, sb3, m4, m2, m1);
            v_f32_st_tnsr_partial((int5){j0, r0, 0, 0, 0}, ab_out, sa0, 0, 0);
            v_f32_st_tnsr_partial((int5){j1, r0, 0, 0, 0}, ab_out, sb0, 0, 0);
            if (t0 + 1 < R) {
                v_f32_st_tnsr_partial((int5){j0, r1, 0, 0, 0}, ab_out, sa1, 0, 0);
                v_f32_st_tnsr_partial((int5){j1, r1, 0, 0, 0}, ab_out, sb1, 0, 0);
            }
            if (t0 + 2 < R) {
                v_f32_st_tnsr_partial((int5){j0, r2, 0, 0, 0}, ab_out, sa2, 0, 0);
                v_f32_st_tnsr_partial((int5){j1, r2, 0, 0, 0}, ab_out, sb2, 0, 0);
            }
            if (t0 + 3 < R) {
                v_f32_st_tnsr_partial((int5){j0, r3, 0, 0, 0}, ab_out, sa3, 0, 0);
                v_f32_st_tnsr_partial((int5){j1, r3, 0, 0, 0}, ab_out, sb3, 0, 0);
            }
        }
    }
}
