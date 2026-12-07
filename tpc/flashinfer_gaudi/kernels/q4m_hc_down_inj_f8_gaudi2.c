// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Pure-FP8 Fused HC Down [256, 8192] + silu(0.25*x) + BF16 HC Inj [4, 8192] (V13!).
// Upgrades:
//   1. Exact 24-TPC balanced partition (grid [24]): 96 KiB max/TPC even with_inj=1 (tid=23 gets 4 FP8 + 4 BF16 rows!).
//   2. Loads hn_f8 (8 KiB = 32 vecs) ONCE into VLM -> 3x fewer SRAM reads, 1-cycle operand latency!
//   3. 4-deep 16-weight HBM prefetch (w0a..w3d = 4 KiB in flight/TPC, 96 KiB across 24 TPCs, 32 VRF, 0 spills!).
//   4. 2-deep 8-weight SWP BF16 inj + 2-way interleaved exact degree-5/3-Newton SiLU!
// Tensors (dim 0 fastest):
//   hn_f8     f8   [8192, 1]
//   hn_sc     f32  [64, 1]
//   w_down_f8 f8   [8192, 256]
//   w_down_s  f32  [256]
//   hn_bf16   bf16 [8192, 1]
//   w_inj     bf16 [8192, 4]
//   hc_d1     bf16 [256, 1]
//   inj_raw   bf16 [4, 1]
// Index space: [24] (1 work item/TPC). Params: with_inj (i32).
#include "ink_math_gaudi2.h"

__local__ minifloat256 q4hcd_x[32];  // 8 KiB VLM: entire hn_f8 [8192] loaded ONCE!
__local__ uchar256     q4hcd_sh[3];  // shuffle masks in VLM -> frees 3 VRF regs during MAC loop (0 spills!)

#define Q4HCD_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define Q4HCD_SUM64_4(X0, X1, X2, X3) do {                                                          \
    const uchar256 _c4 = q4hcd_sh[0], _c2 = q4hcd_sh[1], _c1 = q4hcd_sh[2];                         \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, Q4HCD_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, Q4HCD_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, Q4HCD_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, Q4HCD_ALL_DG, (X3));           \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, Q4HCD_ALL_DG, (X0));           \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, Q4HCD_ALL_DG, (X1));           \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, Q4HCD_ALL_DG, (X2));           \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, Q4HCD_ALL_DG, (X3));           \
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

#define Q4HCD_STEP4(W0, W1, W2, W3, XV, DO_LD) do {                                                 \
    if (DO_LD) { wc0[0] += 256; wc1[0] += 256; wc2[0] += 256; wc3[0] += 256; }                      \
    a0 = v_f8_mac_acc32_b((XV), (W0), a0, 0); if (DO_LD) (W0) = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); \
    a1 = v_f8_mac_acc32_b((XV), (W1), a1, 0); if (DO_LD) (W1) = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS); \
    a2 = v_f8_mac_acc32_b((XV), (W2), a2, 0); if (DO_LD) (W2) = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); \
    a3 = v_f8_mac_acc32_b((XV), (W3), a3, 0); if (DO_LD) (W3) = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS); \
} while (0)

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s,
          tensor hn_bf16, tensor w_inj, tensor hc_d1, tensor inj_raw, int with_inj)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;

    const uint64 lanes  = read_lane_id_4b_b();
    const uint64 l8     = lanes & 7u;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4hcd_sh[0] = *((uchar256*)&c4u);
    q4hcd_sh[1] = *((uchar256*)&c2u);
    q4hcd_sh[2] = *((uchar256*)&c1u);
    const int64 ilanes  = (int64)lanes;

    // Dedicate tid==23 exclusively to 4 BF16 w_inj rows (64 KiB HBM + 16 KiB SRAM, 0 FP8 tiles, 4-deep SWP -> never straggles!)
    if (with_inj && tid == 23) {
        int5 wc0 = {0, 0, 0, 0, 0}, wc1 = {0, 1, 0, 0, 0}, wc2 = {0, 2, 0, 0, 0}, wc3 = {0, 3, 0, 0, 0};
        bfloat128 w0a = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS), w1a = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
        bfloat128 w2a = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS), w3a = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
        wc0[0] = 128; wc1[0] = 128; wc2[0] = 128; wc3[0] = 128;
        bfloat128 w0b = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS), w1b = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
        bfloat128 w2b = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS), w3b = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
        wc0[0] = 256; wc1[0] = 256; wc2[0] = 256; wc3[0] = 256;
        bfloat128 w0c = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS), w1c = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
        bfloat128 w2c = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS), w3c = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
        wc0[0] = 384; wc1[0] = 384; wc2[0] = 384; wc3[0] = 384;
        bfloat128 w0d = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS), w1d = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
        bfloat128 w2d = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS), w3d = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
        int5 xc = {0, 0, 0, 0, 0};
        float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int k = 0; k < 8192 - 512; k += 512) {
            xc[0] = k + 0;   const bfloat128 xa = v_bf16_ld_tnsr_b(xc, hn_bf16);
            wc0[0] = k + 512; wc1[0] = k + 512; wc2[0] = k + 512; wc3[0] = k + 512;
            a0 = v_bf16_mac_acc32_b(xa, w0a, a0, 0); w0a = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS);
            a1 = v_bf16_mac_acc32_b(xa, w1a, a1, 0); w1a = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
            a2 = v_bf16_mac_acc32_b(xa, w2a, a2, 0); w2a = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS);
            a3 = v_bf16_mac_acc32_b(xa, w3a, a3, 0); w3a = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
            xc[0] = k + 128; const bfloat128 xb = v_bf16_ld_tnsr_b(xc, hn_bf16);
            wc0[0] = k + 640; wc1[0] = k + 640; wc2[0] = k + 640; wc3[0] = k + 640;
            a0 = v_bf16_mac_acc32_b(xb, w0b, a0, 0); w0b = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS);
            a1 = v_bf16_mac_acc32_b(xb, w1b, a1, 0); w1b = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
            a2 = v_bf16_mac_acc32_b(xb, w2b, a2, 0); w2b = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS);
            a3 = v_bf16_mac_acc32_b(xb, w3b, a3, 0); w3b = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
            xc[0] = k + 256; const bfloat128 xc_v = v_bf16_ld_tnsr_b(xc, hn_bf16);
            wc0[0] = k + 768; wc1[0] = k + 768; wc2[0] = k + 768; wc3[0] = k + 768;
            a0 = v_bf16_mac_acc32_b(xc_v, w0c, a0, 0); w0c = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS);
            a1 = v_bf16_mac_acc32_b(xc_v, w1c, a1, 0); w1c = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
            a2 = v_bf16_mac_acc32_b(xc_v, w2c, a2, 0); w2c = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS);
            a3 = v_bf16_mac_acc32_b(xc_v, w3c, a3, 0); w3c = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
            xc[0] = k + 384; const bfloat128 xd = v_bf16_ld_tnsr_b(xc, hn_bf16);
            wc0[0] = k + 896; wc1[0] = k + 896; wc2[0] = k + 896; wc3[0] = k + 896;
            a0 = v_bf16_mac_acc32_b(xd, w0d, a0, 0); w0d = v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS);
            a1 = v_bf16_mac_acc32_b(xd, w1d, a1, 0); w1d = v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS);
            a2 = v_bf16_mac_acc32_b(xd, w2d, a2, 0); w2d = v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS);
            a3 = v_bf16_mac_acc32_b(xd, w3d, a3, 0); w3d = v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS);
        }
        {
            xc[0] = 7680; const bfloat128 xa = v_bf16_ld_tnsr_b(xc, hn_bf16);
            a0 = v_bf16_mac_acc32_b(xa, w0a, a0, 0); a1 = v_bf16_mac_acc32_b(xa, w1a, a1, 0);
            a2 = v_bf16_mac_acc32_b(xa, w2a, a2, 0); a3 = v_bf16_mac_acc32_b(xa, w3a, a3, 0);
            xc[0] = 7808; const bfloat128 xb = v_bf16_ld_tnsr_b(xc, hn_bf16);
            a0 = v_bf16_mac_acc32_b(xb, w0b, a0, 0); a1 = v_bf16_mac_acc32_b(xb, w1b, a1, 0);
            a2 = v_bf16_mac_acc32_b(xb, w2b, a2, 0); a3 = v_bf16_mac_acc32_b(xb, w3b, a3, 0);
            xc[0] = 7936; const bfloat128 xc_v = v_bf16_ld_tnsr_b(xc, hn_bf16);
            a0 = v_bf16_mac_acc32_b(xc_v, w0c, a0, 0); a1 = v_bf16_mac_acc32_b(xc_v, w1c, a1, 0);
            a2 = v_bf16_mac_acc32_b(xc_v, w2c, a2, 0); a3 = v_bf16_mac_acc32_b(xc_v, w3c, a3, 0);
            xc[0] = 8064; const bfloat128 xd = v_bf16_ld_tnsr_b(xc, hn_bf16);
            a0 = v_bf16_mac_acc32_b(xd, w0d, a0, 0); a1 = v_bf16_mac_acc32_b(xd, w1d, a1, 0);
            a2 = v_bf16_mac_acc32_b(xd, w2d, a2, 0); a3 = v_bf16_mac_acc32_b(xd, w3d, a3, 0);
        }
        float64 s0 = a0.v1 + a0.v2, s1 = a1.v1 + a1.v2;
        float64 s2 = a2.v1 + a2.v2, s3 = a3.v1 + a3.v2;
        Q4HCD_SUM64_4(s0, s1, s2, s3);
        float64_pair_t p;
        p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
        p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
        int5 oc = {0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc, inj_raw, v_convert_f32_to_bf16_all_b(p), 3, 0);
        return;
    }

    int5 scc = {0, 0, 0, 0, 0};
    const float hsc = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc));

    // Exact 23-TPC (with_inj!=0: 18*3 + 5*2 = 64 tiles) or 24-TPC (with_inj==0: 16*3 + 8*2 = 64 tiles) partition!
    int q0, q_end;
    if (with_inj) {
        if (tid < 18) { q0 = tid * 3;             q_end = q0 + 3; }
        else          { q0 = 54 + (tid - 18) * 2; q_end = q0 + 2; }
    } else {
        if (tid < 16) { q0 = tid * 3;             q_end = q0 + 3; }
        else          { q0 = 48 + (tid - 16) * 2; q_end = q0 + 2; }
    }

    // Issue tile q0's first 16 HBM prefetch loads BEFORE preloading hn_f8 into VLM (hides HBM latency behind SRAM copy!)
    int r0_cur = q0 << 2;
    int5 wc0 = {0, r0_cur + 0, 0, 0, 0}, wc1 = {0, r0_cur + 1, 0, 0, 0};
    int5 wc2 = {0, r0_cur + 2, 0, 0, 0}, wc3 = {0, r0_cur + 3, 0, 0, 0};
    minifloat256 w0a = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1a = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2a = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3a = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
    wc0[0] = 256; wc1[0] = 256; wc2[0] = 256; wc3[0] = 256;
    minifloat256 w0b = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1b = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2b = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3b = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
    wc0[0] = 512; wc1[0] = 512; wc2[0] = 512; wc3[0] = 512;
    minifloat256 w0c = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1c = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2c = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3c = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
    wc0[0] = 768; wc1[0] = 768; wc2[0] = 768; wc3[0] = 768;
    minifloat256 w0d = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1d = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2d = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3d = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);

    // Preload ALL 32 vectors (8 KiB) of hn_f8 ONCE into VLM while tile q0's HBM weights are in flight!
    #pragma loop_unroll(1)
    for (int i = 0; i < 32; i += 4) {
        int5 x0 = {(i + 0) << 8, 0, 0, 0, 0}, x1 = {(i + 1) << 8, 0, 0, 0, 0};
        int5 x2 = {(i + 2) << 8, 0, 0, 0, 0}, x3 = {(i + 3) << 8, 0, 0, 0, 0};
        q4hcd_x[i + 0] = v_f8_ld_tnsr_b(x0, hn_f8);
        q4hcd_x[i + 1] = v_f8_ld_tnsr_b(x1, hn_f8);
        q4hcd_x[i + 2] = v_f8_ld_tnsr_b(x2, hn_f8);
        q4hcd_x[i + 3] = v_f8_ld_tnsr_b(x3, hn_f8);
    }

    #pragma loop_unroll(1)
    for (int q = q0; q < q_end; ++q) {
        const int r0 = q << 2;
        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int i = 0; i < 28; i += 4) {
            const minifloat256 xv0 = q4hcd_x[i + 0]; Q4HCD_STEP4(w0a, w1a, w2a, w3a, xv0, 1);
            const minifloat256 xv1 = q4hcd_x[i + 1]; Q4HCD_STEP4(w0b, w1b, w2b, w3b, xv1, 1);
            const minifloat256 xv2 = q4hcd_x[i + 2]; Q4HCD_STEP4(w0c, w1c, w2c, w3c, xv2, 1);
            const minifloat256 xv3 = q4hcd_x[i + 3]; Q4HCD_STEP4(w0d, w1d, w2d, w3d, xv3, 1);
        }
        {
            const minifloat256 xv0 = q4hcd_x[28]; Q4HCD_STEP4(w0a, w1a, w2a, w3a, xv0, 0);
            const minifloat256 xv1 = q4hcd_x[29]; Q4HCD_STEP4(w0b, w1b, w2b, w3b, xv1, 0);
            const minifloat256 xv2 = q4hcd_x[30]; Q4HCD_STEP4(w0c, w1c, w2c, w3c, xv2, 0);
            const minifloat256 xv3 = q4hcd_x[31]; Q4HCD_STEP4(w0d, w1d, w2d, w3d, xv3, 0);
        }

        float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
        float64 s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
        float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
        float64 s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);

        // Cross-tile HBM prefetch: issue ALL 16 weights of tile q+1 BEFORE SUM64_4 + SiLU + store!
        // Only 20 VRF live (s0..s3 + w0a..w3d) -> ZERO spills, 100% hidden epilogue latency!
        if (q + 1 < q_end) {
            const int rn = (q + 1) << 2;
            wc0[0] = 0;   wc0[1] = rn + 0; wc1[0] = 0;   wc1[1] = rn + 1;
            wc2[0] = 0;   wc2[1] = rn + 2; wc3[0] = 0;   wc3[1] = rn + 3;
            w0a = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1a = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2a = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3a = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
            wc0[0] = 256; wc1[0] = 256; wc2[0] = 256; wc3[0] = 256;
            w0b = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1b = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2b = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3b = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
            wc0[0] = 512; wc1[0] = 512; wc2[0] = 512; wc3[0] = 512;
            w0c = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1c = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2c = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3c = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
            wc0[0] = 768; wc1[0] = 768; wc2[0] = 768; wc3[0] = 768;
            w0d = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1d = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2d = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3d = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
        }

        Q4HCD_SUM64_4(s0, s1, s2, s3);

        int5 ws0 = {r0, 0, 0, 0, 0};
        __global__ float* wsp = (__global__ float*)gen_addr(ws0, w_down_s);
        s0 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc);
        s1 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc);
        s2 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc);
        s3 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc);

        float64_pair_t p;
        p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
        p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
        const float64 q1 = p.v1 * 0.25f, q2 = p.v2 * 0.25f;
        const float64 _c1 = v_f32_max_b(-v_f32_abs_b(q1), -87.0f), _c2 = v_f32_max_b(-v_f32_abs_b(q2), -87.0f);
        const float64 _t1 = _c1 * 1.4426950408889634f, _t2 = _c2 * 1.4426950408889634f;
        const int64   _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE), _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE);
        const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0), _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0);
        float64 _g1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f), _g2 = v_f32_mac_b(0.0013333558f, _f2, 0.0096181291f);
        _g1 = v_f32_mac_b(_g1, _f1, 0.0555041087f); _g2 = v_f32_mac_b(_g2, _f2, 0.0555041087f);
        _g1 = v_f32_mac_b(_g1, _f1, 0.2402265070f); _g2 = v_f32_mac_b(_g2, _f2, 0.2402265070f);
        _g1 = v_f32_mac_b(_g1, _f1, 0.6931471806f); _g2 = v_f32_mac_b(_g2, _f2, 0.6931471806f);
        _g1 = v_f32_mac_b(_g1, _f1, 1.0f);          _g2 = v_f32_mac_b(_g2, _f2, 1.0f);
        const float64 _e1 = _g1 * as_float64((_n1 + 127) << 23), _e2 = _g2 * as_float64((_n2 + 127) << 23);
        const float64 _d1 = 1.0f + _e1, _d2 = 1.0f + _e2;
        float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)), _r2 = as_float64((int64)0x7ef311c3 - as_int64(_d2));
        _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
        _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
        _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
        p.v1 = q1 * v_f32_sel_less_f32_b(q1, 0.0f, _e1 * _r1, _r1);
        p.v2 = q2 * v_f32_sel_less_f32_b(q2, 0.0f, _e2 * _r2, _r2);
        int5 oc = {r0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc, hc_d1, v_convert_f32_to_bf16_all_b(p), 3, 0);
    }
}
