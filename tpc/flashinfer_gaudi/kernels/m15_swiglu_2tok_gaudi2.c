// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Lossless 1-Pass VLM-Resident w_sc SwiGLU + FP8 Q8 (F=19968).
// - ALL 312 BF16 w_sc vecs (78 KiB) permanently resident in VLM -> ZERO w_sc HBM/L0D misses!
// - ZERO in-loop V2S / cache_invalidate / HBM flag scans!
// - Exact per-pair bad bitmask packed into 3 lanes of y_sc[t_first] -> ONE dual-sentinel V2S poll per TPC!
//   Even when 1-2 outlier tokens fire fallback, ZERO extra HBM reads for non-outlier tokens!
#include "m15_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 m15_s2_wsc[312];  // 78 KiB (ALL gate + up w_sc permanently resident!)

static inline float64 m15_s2_rewrite_tok(tensor gu_raw, tensor x_sc, tensor y_f8, tensor y_sc, int t,
                                         bfloat128 tab0, bfloat128 tab1) {
    const int F = 19968;
    const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_sc, SW_L0CS);
    const bfloat128 xb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf});
    bfloat128 m0 = 0, m1 = 0;
    #pragma loop_unroll(1)
    for (int g = 0; g < 156; g += 2) {
        const int d0 = g << 7;
        const bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d0,           t, 0, 0, 0}, gu_raw, SW_L0CS) * xb) * m15_s2_wsc[g + 0];
        const bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d0 + 128,     t, 0, 0, 0}, gu_raw, SW_L0CS) * xb) * m15_s2_wsc[g + 1];
        const bfloat128 ru0 =  v_bf16_ld_tnsr_b((int5){F + d0,       t, 0, 0, 0}, gu_raw, SW_L0CS) * m15_s2_wsc[156 + g + 0];
        const bfloat128 ru1 =  v_bf16_ld_tnsr_b((int5){F + d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS) * m15_s2_wsc[156 + g + 1];
        bfloat128 s0, s1;
        BF16_SIG2_LUT(rg0, rg1, tab0, tab1, s0, s1);
        m0 = v_bf16_max_b(m0, v_bf16_abs_b((rg0 * s0) * ru0));
        m1 = v_bf16_max_b(m1, v_bf16_abs_b((rg1 * s1) * ru1));
    }
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
    const float64 amax_v = m5_r_max64(v_f32_max_b(fp.v1, fp.v2));
    const float64 sc_raw = (amax_v + 1.0e-8f) * (1.0f / 240.0f);
    const float64 inv_s  = m15_recip_fast64(sc_raw);
    const bfloat128 ib   = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
    v_f32_st_tnsr((int5){0, t, 0, 0, 0}, y_sc, sc_raw * xf);
    #pragma loop_unroll(1)
    for (int g = 0; g < 156; g += 2) {
        const int d0 = g << 7;
        const bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d0,           t, 0, 0, 0}, gu_raw, SW_L0CS) * xb) * m15_s2_wsc[g + 0];
        const bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d0 + 128,     t, 0, 0, 0}, gu_raw, SW_L0CS) * xb) * m15_s2_wsc[g + 1];
        const bfloat128 ru0 =  v_bf16_ld_tnsr_b((int5){F + d0,       t, 0, 0, 0}, gu_raw, SW_L0CS) * m15_s2_wsc[156 + g + 0];
        const bfloat128 ru1 =  v_bf16_ld_tnsr_b((int5){F + d0 + 128, t, 0, 0, 0}, gu_raw, SW_L0CS) * m15_s2_wsc[156 + g + 1];
        bfloat128 s0, s1;
        BF16_SIG2_LUT(rg0, rg1, tab0, tab1, s0, s1);
        v_f8_st_tnsr((int5){d0, t, 0, 0, 0}, y_f8,
                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){((rg0 * s0) * ru0) * ib, ((rg1 * s1) * ru1) * ib},
                                                SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
    return amax_v;
}

void main(tensor gu_raw, tensor x_sc, tensor w_sc, tensor y_f8, tensor y_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int F = 19968;
    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);
    #pragma loop_unroll(1)
    for (int g = 0; g < 156; ++g) {
        m15_s2_wsc[g]       = v_bf16_ld_tnsr_b((int5){g << 7,       0, 0, 0, 0}, w_sc);
        m15_s2_wsc[156 + g] = v_bf16_ld_tnsr_b((int5){F + (g << 7), 0, 0, 0, 0}, w_sc);
    }
    const uint64 il = read_lane_id_4b_b();
    const uint64 l8 = il & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);

    float64 s_est0 = (float64)0.05f, s_est1 = (float64)0.05f;
    // Per-token bad bitmask packed in VRF: lane `k` (k = 1..60) holds word (t-t_first)/32 bit (t-t_first)%32;
    // lane 30 holds `any_bad` OR across all tokens. Max chunk per TPC = 2048/24 = 86 tokens -> 3 words (lanes 1..3)!
    uint64 bad_w = (uint64)0;
    float64 first_sc = (float64)0.0f;
    int t = start[0];
    // Seed s_est0/s_est1 cleanly from the first pair via exact 2-pass (0% initial fallback storm on ANY layer scale!).
    if (t + 1 < end[0]) {
        const float64 a0_init = m15_s2_rewrite_tok(gu_raw, x_sc, y_f8, y_sc, t + 0, tab0, tab1);
        const float64 a1_init = m15_s2_rewrite_tok(gu_raw, x_sc, y_f8, y_sc, t + 1, tab0, tab1);
        s_est0 = v_f32_sel_grt_f32_b(a0_init, (float64)1.0e-6f, a0_init * (1.0f / 80.0f), (float64)0.05f);
        s_est1 = v_f32_sel_grt_f32_b(a1_init, (float64)1.0e-6f, a1_init * (1.0f / 80.0f), (float64)0.05f);
        t += 2;
    }
    const int t_first = t;
    for (; t + 1 < end[0]; t += 2) {
        const float64 xf0 = v_f32_ld_tnsr_b((int5){0, t + 0, 0, 0, 0}, x_sc, SW_L0CS);
        const float64 xf1 = v_f32_ld_tnsr_b((int5){0, t + 1, 0, 0, 0}, x_sc, SW_L0CS);
        const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0, xf0});
        const bfloat128 xb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf1, xf1});
        const float64 is0 = m15_recip_fast64(s_est0), is1 = m15_recip_fast64(s_est1);
        const bfloat128 ib0 = v_convert_f32_to_bf16_all_b((float64_pair_t){is0, is0});
        const bfloat128 ib1 = v_convert_f32_to_bf16_all_b((float64_pair_t){is1, is1});
        bfloat128 m00 = 0, m01 = 0, m10 = 0, m11 = 0;
        #pragma loop_unroll(1)
        for (int g = 0; g < 156; g += 2) {
            const int d0 = g << 7;
            const bfloat128 wg0 = m15_s2_wsc[g + 0], wg1 = m15_s2_wsc[g + 1];
            const bfloat128 wu0 = m15_s2_wsc[156 + g + 0], wu1 = m15_s2_wsc[156 + g + 1];
            const bfloat128 rg0 = (v_bf16_ld_tnsr_b((int5){d0,           t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wg0;
            const bfloat128 rg1 = (v_bf16_ld_tnsr_b((int5){d0 + 128,     t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * xb0) * wg1;
            const bfloat128 rg2 = (v_bf16_ld_tnsr_b((int5){d0,           t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wg0;
            const bfloat128 rg3 = (v_bf16_ld_tnsr_b((int5){d0 + 128,     t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * xb1) * wg1;
            const bfloat128 ru0 =  v_bf16_ld_tnsr_b((int5){F + d0,       t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * wu0;
            const bfloat128 ru1 =  v_bf16_ld_tnsr_b((int5){F + d0 + 128, t + 0, 0, 0, 0}, gu_raw, SW_L0CS) * wu1;
            const bfloat128 ru2 =  v_bf16_ld_tnsr_b((int5){F + d0,       t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * wu0;
            const bfloat128 ru3 =  v_bf16_ld_tnsr_b((int5){F + d0 + 128, t + 1, 0, 0, 0}, gu_raw, SW_L0CS) * wu1;
            bfloat128 s0, s1, s2, s3;
            M15_BF16_SIG4_LUT(rg0, rg1, rg2, rg3, tab0, tab1, s0, s1, s2, s3);
            const bfloat128 y0 = (rg0 * s0) * ru0, y1 = (rg1 * s1) * ru1;
            const bfloat128 y2 = (rg2 * s2) * ru2, y3 = (rg3 * s3) * ru3;
            m00 = v_bf16_max_b(m00, v_bf16_abs_b(y0)); m01 = v_bf16_max_b(m01, v_bf16_abs_b(y1));
            m10 = v_bf16_max_b(m10, v_bf16_abs_b(y2)); m11 = v_bf16_max_b(m11, v_bf16_abs_b(y3));
            v_f8_st_tnsr((int5){d0, t + 0, 0, 0, 0}, y_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){y0 * ib0, y1 * ib0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr((int5){d0, t + 1, 0, 0, 0}, y_f8,
                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){y2 * ib1, y3 * ib1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m00, m01));
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m10, m11));
        float64 a0 = v_f32_max_b(f0.v1, f0.v2), a1 = v_f32_max_b(f1.v1, f1.v2);
        a0 = v_f32_max_b(a0, v_f32_mov_dual_group_all_b(a0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        a1 = v_f32_max_b(a1, v_f32_mov_dual_group_all_b(a1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        a0 = v_f32_max_b(a0, v_f32_mov_dual_group_all_b(a0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        a1 = v_f32_max_b(a1, v_f32_mov_dual_group_all_b(a1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        a0 = v_f32_max_b(a0, v_f32_mov_group_b(a0, 0xffffffff, 63, 0));
        a1 = v_f32_max_b(a1, v_f32_mov_group_b(a1, 0xffffffff, 63, 0));
        a0 = v_f32_max_b(a0, v_f32_shuffle_b(a0, c4m, 0, a0)); a1 = v_f32_max_b(a1, v_f32_shuffle_b(a1, c4m, 0, a1));
        a0 = v_f32_max_b(a0, v_f32_shuffle_b(a0, c2m, 0, a0)); a1 = v_f32_max_b(a1, v_f32_shuffle_b(a1, c2m, 0, a1));
        a0 = v_f32_max_b(a0, v_f32_shuffle_b(a0, c1m, 0, a0)); a1 = v_f32_max_b(a1, v_f32_shuffle_b(a1, c1m, 0, a1));
        const int64 nz0 = v_i32_sel_grt_f32_b(a0, (float64)0.0f, (int64)1, (int64)0);
        const int64 nz1 = v_i32_sel_grt_f32_b(a1, (float64)0.0f, (int64)1, (int64)0);
        const uint64 b0 = as_uint64(nz0 & (v_i32_sel_grt_f32_b(a0, s_est0 * (float64)235.0f, (int64)1, (int64)0) |
                                           v_i32_sel_less_f32_b(a0, s_est0 * (float64)2.0f, (int64)1, (int64)0)));
        const uint64 b1 = as_uint64(nz1 & (v_i32_sel_grt_f32_b(a1, s_est1 * (float64)235.0f, (int64)1, (int64)0) |
                                           v_i32_sel_less_f32_b(a1, s_est1 * (float64)2.0f, (int64)1, (int64)0)));
        // Pack 2 bits per pair directly into lane `1 + (rel >> 5)` at bit `(rel & 31)`!
        const int rel = t - t_first;
        const unsigned ln = (unsigned)(1 + (rel >> 5));
        const unsigned sh = (unsigned)(rel & 31);
        const uint64 b_pair = (b0 | (b1 << 1)) << sh;
        bad_w = v_u32_sel_eq_u32_b(il, ln, bad_w | b_pair, bad_w);
        bad_w = v_u32_sel_eq_u32_b(il, 30u, bad_w | b0 | b1, bad_w);
        const float64 sc0_out = s_est0 * xf0;
        const float64 sc1_out = s_est1 * xf1;
        if (t == t_first) first_sc = sc0_out;
        v_f32_st_tnsr((int5){0, t + 0, 0, 0, 0}, y_sc, sc0_out);
        v_f32_st_tnsr((int5){0, t + 1, 0, 0, 0}, y_sc, sc1_out);
        s_est0 = v_f32_sel_grt_f32_b(a0, (float64)1.0e-6f, a0 * (1.0f / 80.0f), s_est0);
        s_est1 = v_f32_sel_grt_f32_b(a1, (float64)1.0e-6f, a1 * (1.0f / 80.0f), s_est1);
    }
    const int t_pair_end = t;
    if (t < end[0]) m15_s2_rewrite_tok(gu_raw, x_sc, y_f8, y_sc, t, tab0, tab1);

    // ONE single dual-sentinel V2S poll per TPC (cost: ~15 us total, ZERO per-token HBM flag reads!).
    if (t_pair_end > t_first) {
        const int5 c0 = {0, t_first, 0, 0, 0};
        const int5 m0c = {31, t_first, 0, 0, 0}, m1c = {63, t_first, 0, 0, 0};
        __global__ int* pm0 = (__global__ int*)gen_addr(m0c, y_sc);
        __global__ int* pm1 = (__global__ int*)gen_addr(m1c, y_sc);
        const unsigned mag0 = ((unsigned)s_i32_ld_g(pm0, SW_L0CD)) ^ 0xA5A55A5Au;
        const unsigned mag1 = ((unsigned)s_i32_ld_g(pm1, SW_L0CD)) ^ 0x5A5AA5A5u;
        uint64 u = v_u32_sel_eq_u32_b(il, 0u, as_uint64(first_sc), bad_w);
        u = v_u32_sel_eq_u32_b(il, 31u, (uint64)mag0, u);
        u = v_u32_sel_eq_u32_b(il, 63u, (uint64)mag1, u);
        v_u32_st_tnsr(c0, y_sc, u);
        #pragma loop_unroll(1)
        for (int spin = 0; spin < 4096; ++spin) {
            cache_invalidate(SW_D | SW_RST_D_PREF);
            if ((unsigned)s_i32_ld_g(pm0, SW_L0CD) == mag0 && (unsigned)s_i32_ld_g(pm1, SW_L0CD) == mag1) break;
        }
        const unsigned any_b = (unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){30, t_first, 0, 0, 0}, y_sc), SW_L0CD);
        unsigned bms[4] = {0u, 0u, 0u, 0u};
        const int n_tok = t_pair_end - t_first;
        const int n_w = (n_tok + 31) >> 5;
        if (any_b != 0u) {
            #pragma loop_unroll(1)
            for (int w = 0; w < n_w && w < 4; ++w) {
                bms[w] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){1 + w, t_first, 0, 0, 0}, y_sc), SW_L0CD);
            }
        }
        // Restore ALL 64 lanes of y_sc[t_first] to first_sc (downstream m15_pan_2tok reads full 64-lane vector!).
        v_f32_st_tnsr(c0, y_sc, first_sc);
        if (any_b != 0u) {
            #pragma loop_unroll(1)
            for (int w = 0; w < n_w && w < 4; ++w) {
                unsigned bm = bms[w];
                int bit = 0;
                while (bm != 0u) {
                    if (bm & 1u) {
                        const int rr = t_first + (w << 5) + bit;
                        if (rr < t_pair_end) m15_s2_rewrite_tok(gu_raw, x_sc, y_f8, y_sc, rr, tab0, tab1);
                    }
                    bm >>= 1;
                    ++bit;
                }
            }
        }
    }
}
