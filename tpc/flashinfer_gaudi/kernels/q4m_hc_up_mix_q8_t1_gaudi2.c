// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Compact 2-Stage HC Stage-2: W_up_f8_T + Sigmoid + 4-Stream Mix + FP8 Quant (V15)!
// Replaces MME d_hc_up (5.05 us) + SOB (1.5 us) + TPC hc_mix_q8_bf16 (4.50 us) = 11.05 us with ONE <8 KiB 16-TPC kernel!
// ZERO Barrier 1 (hc_d1 [256] is already in SRAM from hc_down_inj_f8!) + SINGLE 1-line (256B) packed Barrier 2!
// Tensors (dim 0 fastest):
//   0: hc_d1     bf16 [256, 1]
//   1: w_up_f8_t f8   [256, 2, 16, 256]   (512B contiguous stride across 16 TPCs!)
//   2: w_up_s    bf16 [8192]              (SRAM)
//   3: hn_bf16   bf16 [8192, 1]           (SRAM)
//   4: hc_sync   i32  [64, 4]             (SRAM; row 3 holds packed 16x {lm, mag} = 1 single 256B cache line!)
//   5: x_in      bf16 [2048, 1]
//   6: xq_f8     f8   [2048, 1]           (128B aligned per TPC -> zero beat overlap!)
//   7: xq_sc     f32  [64, 1]
// Index space: [16] (16 TPCs, cg=tid). Params: write_bf16 (i32).
#include "bf16_sig_lut_gaudi2.h"

__local__ unsigned int q4hcu2_d1[128];  // 512 B SLM: 256 exact BF16 hc_d1 values

#define Q4HCU2_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline bf16 q4hcu2_u16_to_bf16(unsigned int u) {
    unsigned short s = (unsigned short)u;
    return *((bf16*)&s);
}

static inline float64 q4hcu2_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCU2_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCU2_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4hcu2_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4HCU2_STEP(WA, WB, DK, DO_LD) do {                                                        \
    const bfloat128_pair_t _pA = v_convert_f8_to_bf16_all_b((WA));                                 \
    if (DO_LD) { (WA) = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] += 1; }                    \
    const bfloat128_pair_t _pB = v_convert_f8_to_bf16_all_b((WB));                                 \
    if (DO_LD) { (WB) = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] += 1; }                    \
    u0 = v_bf16_mac_acc32_b(_pA.v1, (DK), u0, 0);                                                  \
    u1 = v_bf16_mac_acc32_b(_pA.v2, (DK), u1, 0);                                                  \
    u2 = v_bf16_mac_acc32_b(_pB.v1, (DK), u2, 0);                                                  \
    u3 = v_bf16_mac_acc32_b(_pB.v2, (DK), u3, 0);                                                  \
} while (0)

void main(tensor hc_d1, tensor w_up_f8_t, tensor w_up_s, tensor hn_bf16,
          tensor hc_sync, tensor x_in, tensor xq_f8, tensor xq_sc, int write_bf16)
{
    const int cg = get_index_space_offset()[0];
    if (cg >= 16) return;

    // Issue 4-deep HBM prefetch of W_up_f8_T FIRST while loading 512B hc_d1 from SRAM!
    int5 upA = {0, 0, cg, 0, 0}, upB = {0, 1, cg, 0, 0};
    minifloat256 wA0 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 1;
    minifloat256 wB0 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 1;
    minifloat256 wA1 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 2;
    minifloat256 wB1 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 2;
    minifloat256 wA2 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 3;
    minifloat256 wB2 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 3;
    minifloat256 wA3 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 4;
    minifloat256 wB3 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 4;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 d1c0 = {0, 0, 0, 0, 0}, d1c1 = {128, 0, 0, 0, 0};
    int5 myc  = {(cg << 1) + 1, 3, 0, 0, 0};
    prefetch((__global__ void*)gen_addr(d1c0, hc_d1));
    prefetch((__global__ void*)gen_addr(d1c1, hc_d1));
    prefetch((__global__ void*)gen_addr(myc, hc_sync));

    const int mag = s_i32_ld_g((__global__ int*)gen_addr(myc, hc_sync)) + 1;
    __global__ int* dp = (__global__ int*)gen_addr(d1c0, hc_d1);
    #pragma loop_unroll(1)
    for (int i = 0; i < 128; ++i) q4hcu2_d1[i] = (unsigned int)s_i32_ld_g_inc(&dp);

    // 4-deep SWP GEMV: W_up_f8_T (128 KiB/TPC = 2.097 MiB total) x exact BF16 d1[0..255]
    float128 u0 = {0}, u1 = {0}, u2 = {0}, u3 = {0};
    #pragma loop_unroll(1)
    for (int kp = 0; kp < 126; kp += 2) {
        const unsigned int pk0 = q4hcu2_d1[kp + 0];
        const unsigned int pk1 = q4hcu2_d1[kp + 1];
        Q4HCU2_STEP(wA0, wB0, q4hcu2_u16_to_bf16(pk0),       1);
        Q4HCU2_STEP(wA1, wB1, q4hcu2_u16_to_bf16(pk0 >> 16), 1);
        Q4HCU2_STEP(wA2, wB2, q4hcu2_u16_to_bf16(pk1),       1);
        Q4HCU2_STEP(wA3, wB3, q4hcu2_u16_to_bf16(pk1 >> 16), 1);
    }
    {
        const unsigned int pk0 = q4hcu2_d1[126];
        const unsigned int pk1 = q4hcu2_d1[127];
        Q4HCU2_STEP(wA0, wB0, q4hcu2_u16_to_bf16(pk0),       0);
        Q4HCU2_STEP(wA1, wB1, q4hcu2_u16_to_bf16(pk0 >> 16), 0);
        Q4HCU2_STEP(wA2, wB2, q4hcu2_u16_to_bf16(pk1),       0);
        Q4HCU2_STEP(wA3, wB3, q4hcu2_u16_to_bf16(pk1 >> 16), 0);
    }

    const int col = cg << 7;
    int5 c0 = {col,        0, 0, 0, 0}, c1 = {2048 + col, 0, 0, 0, 0};
    int5 c2 = {4096 + col, 0, 0, 0, 0}, c3 = {6144 + col, 0, 0, 0, 0};
    const float64_pair_t ws0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, w_up_s, SW_L0CS));
    const float64_pair_t ws1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, w_up_s, SW_L0CS));
    const float64_pair_t ws2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, w_up_s, SW_L0CS));
    const float64_pair_t ws3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, w_up_s, SW_L0CS));
    const bfloat128 h0 = v_bf16_ld_tnsr_b(c0, hn_bf16, SW_L0CS);
    const bfloat128 h1 = v_bf16_ld_tnsr_b(c1, hn_bf16, SW_L0CS);
    const bfloat128 h2 = v_bf16_ld_tnsr_b(c2, hn_bf16, SW_L0CS);
    const bfloat128 h3 = v_bf16_ld_tnsr_b(c3, hn_bf16, SW_L0CS);

    const float64_pair_t f0 = {u0.v1 * ws0.v1, u0.v2 * ws0.v2};
    const float64_pair_t f1 = {u1.v1 * ws1.v1, u1.v2 * ws1.v2};
    const float64_pair_t f2 = {u2.v1 * ws2.v1, u2.v2 * ws2.v2};
    const float64_pair_t f3 = {u3.v1 * ws3.v1, u3.v2 * ws3.v2};
    const bfloat128 ub0 = v_convert_f32_to_bf16_all_b(f0);
    const bfloat128 ub1 = v_convert_f32_to_bf16_all_b(f1);
    const bfloat128 ub2 = v_convert_f32_to_bf16_all_b(f2);
    const bfloat128 ub3 = v_convert_f32_to_bf16_all_b(f3);

    bfloat128 tab0, tab1;
    bf16_sig_lut_qtr_init(&tab0, &tab1);
    bfloat128 sg0, sg1, sg2, sg3;
    BF16_SIG4_LUT_QTR(ub0, ub1, ub2, ub3, tab0, tab1, sg0, sg1, sg2, sg3);

    float128 pa0 = {0}, pa1 = {0};
    pa0 = v_bf16_mac_acc32_b(sg0, h0, pa0, 0);
    pa1 = v_bf16_mac_acc32_b(sg1, h1, pa1, 0);
    pa0 = v_bf16_mac_acc32_b(sg2, h2, pa0, 0);
    pa1 = v_bf16_mac_acc32_b(sg3, h3, pa1, 0);
    const float64_pair_t pf = {pa0.v1 + pa1.v1, pa0.v2 + pa1.v2};
    const bfloat128 xb = v_convert_f32_to_bf16_all_b(pf);
    if (write_bf16) v_bf16_st_tnsr(c0, x_in, xb);

    // Compact 1-line (256B) 16-TPC Barrier 2 (single gen_addr + ld_g_inc -> <350 B code!)
    const int64 ilanes = (int64)read_lane_id_4b_b();
    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(xb));
    const float64 lm = q4hcu2_max64(v_f32_max_b(mxf.v1, mxf.v2));
    const int64 b2 = v_i32_sel_eq_i32_b(ilanes, 0, as_int64(lm), (int64)mag);
    int5 st2 = {cg << 1, 3, 0, 0, 0};
    v_i32_st_tnsr_partial(st2, hc_sync, b2, 1, 0);

    int5 r3c = {0, 3, 0, 0, 0};
    __global__ int* base = (__global__ int*)gen_addr(r3c, hc_sync);
    float gmx = 0.0f;
    cache_invalidate(SW_D | SW_RST_D_PREF);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 65536; ++poll) {
        __global__ int* fp = base;
        float mx_try = 0.0f;
        int ok = 1;
        #pragma loop_unroll(1)
        for (int p = 0; p < 16; ++p) {
            const int lm_b = s_i32_ld_g_inc(&fp);
            const int flg  = s_i32_ld_g_inc(&fp);
            if (flg != mag) { ok = 0; break; }
            const float v = *((float*)&lm_b);
            if (v > mx_try) mx_try = v;
        }
        if (ok) { gmx = mx_try; break; }
        cache_invalidate(SW_D | SW_RST_D_PREF);
    }

    const float64 sc_v = ((float64)gmx + 1e-8f) * (1.0f / 240.0f);
    float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    const float64_pair_t invp = {inv_v, inv_v};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
    if (cg == 0) {
        int5 scc_o = {0, 0, 0, 0, 0};
        v_f32_st_tnsr(scc_o, xq_sc, sc_v);
    }
    v_f8_st_tnsr_partial(c0, xq_f8, q4hcu2_lo128(xb * inv_b), 127, 0);
}
