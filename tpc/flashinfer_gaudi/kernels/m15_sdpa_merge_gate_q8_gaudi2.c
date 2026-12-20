// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Hybrid Synapse SDPA Post-Op (100% vectorized, ZERO scalar HBM stalls!):
//   mode == 0: Online-softmax merge over n_splits (1..N) of sdpa_recomp_fwd_hf8 outputs (o, m, linv)
//              + Attention sigmoid gate multiply + Dynamic FP8 E4M3 row-quant for o_proj!
//              o_all: bf16 [128, T, 16, 2, n_splits]
//              m_all: bf16 [T, 16, 2, n_splits]
//              l_all: bf16 [T, 16, 2, n_splits]  (linv = 1 / sum_exp)
//              g_sig: bf16 [4096, T]
//              o_f8:  f8   [4096, T]
//              o_sc:  f32  [64, T]
//              Scalars: mode=0, n_splits, ring_ep_m=0
//              Grid: [T] (split dim 0 across 24 TPCs)
//   mode == 1: Contiguous 4096-row FP8 ring-buffer gather for sliding-window sdpa_recomp_fwd_hf8!
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_smg_buf[2][32];  // 16 KiB VLM (2 rows x 32 heads)
__local__ bfloat128 m15_smg_w[160];      // 40 KiB VLM (ns<=5: 5 splits x 32 heads precomputed ONCE/128tok; ns>5 aliases pe[64]/po[64]!)
#define M15_SMG_PE(idx) (*((__local__ float64*)&m15_smg_w[idx]))
#define M15_SMG_PO(idx) (*((__local__ float64*)&m15_smg_w[64 + (idx)]))

#define M15_OR64_X4(X0, X1, X2, X3, C4, C2, C1) do { \
    int64 _i0 = as_int64(X0), _i1 = as_int64(X1), _i2 = as_int64(X2), _i3 = as_int64(X3); \
    _i0 |= v_i32_mov_dual_group_all_b(_i0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i1 |= v_i32_mov_dual_group_all_b(_i1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i2 |= v_i32_mov_dual_group_all_b(_i2, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i3 |= v_i32_mov_dual_group_all_b(_i3, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i0 |= v_i32_mov_dual_group_all_b(_i0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i1 |= v_i32_mov_dual_group_all_b(_i1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i2 |= v_i32_mov_dual_group_all_b(_i2, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i3 |= v_i32_mov_dual_group_all_b(_i3, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i0 |= v_i32_mov_group_b(_i0, 0xffffffff, 63, 0); \
    _i1 |= v_i32_mov_group_b(_i1, 0xffffffff, 63, 0); \
    _i2 |= v_i32_mov_group_b(_i2, 0xffffffff, 63, 0); \
    _i3 |= v_i32_mov_group_b(_i3, 0xffffffff, 63, 0); \
    _i0 |= v_i32_shuffle_b(_i0, (C4), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C4), 0, _i1); \
    _i2 |= v_i32_shuffle_b(_i2, (C4), 0, _i2); \
    _i3 |= v_i32_shuffle_b(_i3, (C4), 0, _i3); \
    _i0 |= v_i32_shuffle_b(_i0, (C2), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C2), 0, _i1); \
    _i2 |= v_i32_shuffle_b(_i2, (C2), 0, _i2); \
    _i3 |= v_i32_shuffle_b(_i3, (C2), 0, _i3); \
    _i0 |= v_i32_shuffle_b(_i0, (C1), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C1), 0, _i1); \
    _i2 |= v_i32_shuffle_b(_i2, (C1), 0, _i2); \
    _i3 |= v_i32_shuffle_b(_i3, (C1), 0, _i3); \
    (X0) = as_float64(_i0); (X1) = as_float64(_i1); (X2) = as_float64(_i2); (X3) = as_float64(_i3); \
} while (0)

#define M15_OR64_X2(X0, X1, C4, C2, C1) do { \
    int64 _i0 = as_int64(X0), _i1 = as_int64(X1); \
    _i0 |= v_i32_mov_dual_group_all_b(_i0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i1 |= v_i32_mov_dual_group_all_b(_i1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    _i0 |= v_i32_mov_dual_group_all_b(_i0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i1 |= v_i32_mov_dual_group_all_b(_i1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    _i0 |= v_i32_mov_group_b(_i0, 0xffffffff, 63, 0); \
    _i1 |= v_i32_mov_group_b(_i1, 0xffffffff, 63, 0); \
    _i0 |= v_i32_shuffle_b(_i0, (C4), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C4), 0, _i1); \
    _i0 |= v_i32_shuffle_b(_i0, (C2), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C2), 0, _i1); \
    _i0 |= v_i32_shuffle_b(_i0, (C1), 0, _i0); \
    _i1 |= v_i32_shuffle_b(_i1, (C1), 0, _i1); \
    (X0) = as_float64(_i0); (X1) = as_float64(_i1); \
} while (0)

static inline float64 m15_smg_bcast_lane(float64 vec, int lane, int64 lanes) {
    return m5_r_sum64(v_f32_sel_eq_i32_b(lanes, lane, vec, (float64)0.0f));
}

void main(tensor o_all, tensor m_all, tensor l_all, tensor g_sig, tensor o_f8, tensor o_sc,
          int mode, int n_splits, int ring_ep_m)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    if (mode == 1) {
        const int cap = n_splits;
        const int mask_c = cap - 1;
        for (int kh = start[1]; kh < end[1]; ++kh) {
            for (int r = start[0]; r < end[0]; ++r) {
                const int sr = (ring_ep_m + r) & mask_c;
                const minifloat256 kv = v_f8_ld_tnsr_b((int5){0, sr, kh, 0, 0}, o_all, SW_L0CS);
                const minifloat256 vv = v_f8_ld_tnsr_b((int5){0, sr, kh, 0, 0}, m_all, SW_L0CS);
                v_f8_st_tnsr((int5){0, r, kh, 0, 0}, o_f8,  kv);
                v_f8_st_tnsr((int5){0, r, kh, 0, 0}, g_sig, vv);
            }
        }
        return;
    }

    if (n_splits == 1) {
        for (int t = start[0]; t < end[0]; ++t) {
            bfloat128 mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
            #pragma loop_unroll(1)
            for (int h = 0; h < 32; h += 4) {
                const int k0 = h >> 4, q0 = h & 15;
                const bfloat128 y0 = v_bf16_ld_tnsr_b((int5){0, t, q0 + 0, k0, 0}, o_all, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y1 = v_bf16_ld_tnsr_b((int5){0, t, q0 + 1, k0, 0}, o_all, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y2 = v_bf16_ld_tnsr_b((int5){0, t, q0 + 2, k0, 0}, o_all, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                const bfloat128 y3 = v_bf16_ld_tnsr_b((int5){0, t, q0 + 3, k0, 0}, o_all, SW_L0CS) *
                                     v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                m15_smg_buf[0][h + 0] = y0; m15_smg_buf[0][h + 1] = y1;
                m15_smg_buf[0][h + 2] = y2; m15_smg_buf[0][h + 3] = y3;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                mx2 = v_bf16_max_b(mx2, v_bf16_abs_b(y2));
                mx3 = v_bf16_max_b(mx3, v_bf16_abs_b(y3));
            }
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(
                v_bf16_max_b(v_bf16_max_b(mx0, mx1), v_bf16_max_b(mx2, mx3)));
            const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m15_recip_fast64(sc_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, o_sc, sc_v);
            #pragma loop_unroll(1)
            for (int h = 0; h < 32; h += 4) {
                const bfloat128_pair_t p0 = {m15_smg_buf[0][h + 0] * inv_b, m15_smg_buf[0][h + 1] * inv_b};
                const bfloat128_pair_t p1 = {m15_smg_buf[0][h + 2] * inv_b, m15_smg_buf[0][h + 3] * inv_b};
                v_f8_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, o_f8,
                             v_convert_bf16_to_f8_all_b(p0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                v_f8_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, o_f8,
                             v_convert_bf16_to_f8_all_b(p1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
        }
        return;
    }

    // Vectorized multi-split merge: loads m_all/l_all in 128-token chunks ONCE per head -> ZERO scalar HBM misses!
    const int ns = n_splits <= 64 ? n_splits : 64;
    const int64 lanes = (int64)read_lane_id_4b_b();
    const float64 log2e = (float64)1.4426950408889634f;
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 neg_grd = (float64)(-1.0e20f);

    int t0 = start[0];
    while (t0 < end[0]) {
        const int t_base = t0 & ~127;
        int t_lim = t_base + 128;
        if (t_lim > end[0]) t_lim = end[0];

        // Process 4 tokens at a time (m15_smg_buf[4][32] = 32 KiB VLM) -> wait: compute head weights ONCE per 128-tok chunk!
        // Group heads outer, wait: keep per-4-token mx in loop by processing t in blocks of 4?
        // Even better: for each 4-token block, load m/l from L0-cached 128-token line (or load once per head when ns<=8)!
        // With L0 cache (NO SW_L0CS on m_all/l_all!), 128-token chunk stays 100% resident in L0D across all 32 blocks!
        // Fast path for ns<=5 (covers 100% of ctx<=32K!): precompute normalized BF16 weights for ALL 32 heads ONCE per 128-tok chunk!
        if (ns <= 5) {
            const uint64 l8 = read_lane_id_4b_b() & 7u;
            const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 c4m = *((const uchar256*)&c4u);
            const uchar256 c2m = *((const uchar256*)&c2u);
            const uchar256 c1m = *((const uchar256*)&c1u);
            #pragma loop_unroll(1)
            for (int h = 0; h < 32; ++h) {
                const int k0 = h >> 4, q0 = h & 15;
                float64 mme = neg_inf, mmo = neg_inf;
                for (int s = 0; s < ns; ++s) {
                    const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                    mme = v_f32_max_b(mme, mv.v1);
                    mmo = v_f32_max_b(mmo, mv.v2);
                }
                float64 se = (float64)0.0f, so = (float64)0.0f;
                for (int s = 0; s < ns; ++s) {
                    const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                    const float64_pair_t lv = v_convert_bf16_to_f32_all_b(
                        v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, l_all));
                    const float64 we = v_f32_sel_grt_f32_b(mv.v1, neg_grd,
                        v_f32_sel_grt_f32_b(lv.v1, (float64)0.0f,
                            m15_exp2_le0_64((mv.v1 - mme) * log2e) * m15_recip_fast64(v_f32_max_b(lv.v1, (float64)1.0e-30f)),
                            (float64)0.0f), (float64)0.0f);
                    const float64 wo = v_f32_sel_grt_f32_b(mv.v2, neg_grd,
                        v_f32_sel_grt_f32_b(lv.v2, (float64)0.0f,
                            m15_exp2_le0_64((mv.v2 - mmo) * log2e) * m15_recip_fast64(v_f32_max_b(lv.v2, (float64)1.0e-30f)),
                            (float64)0.0f), (float64)0.0f);
                    m15_smg_w[s * 32 + h] = v_convert_f32_to_bf16_all_b((float64_pair_t){we, wo});
                    se += we; so += wo;
                }
                const float64 ise = v_f32_sel_grt_f32_b(se, (float64)0.0f, m15_recip_fast64(v_f32_max_b(se, (float64)1.0e-30f)), (float64)0.0f);
                const float64 iso = v_f32_sel_grt_f32_b(so, (float64)0.0f, m15_recip_fast64(v_f32_max_b(so, (float64)1.0e-30f)), (float64)0.0f);
                const bfloat128 isb = v_convert_f32_to_bf16_all_b((float64_pair_t){ise, iso});
                for (int s = 0; s < ns; ++s) {
                    m15_smg_w[s * 32 + h] = m15_smg_w[s * 32 + h] * isb;
                }
            }
            for (int tb = t0; tb < t_lim; tb += 2) {
                int nb = t_lim - tb;
                if (nb > 2) nb = 2;
                if (nb == 2 && ((tb & 1) == 0)) {
                    const int le0 = (tb - t_base) >> 1;
                    bfloat128 mx0 = 0, mx1 = 0;
                    #pragma loop_unroll(1)
                    for (int h = 0; h < 32; ++h) {
                        const int k0 = h >> 4, q0 = h & 15;
                        bfloat128 a0 = 0, a1 = 0;
                        int s = 0;
                        for (; s + 1 < ns; s += 2) {
                            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(m15_smg_w[(s + 0) * 32 + h]);
                            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(m15_smg_w[(s + 1) * 32 + h]);
                            float64 p00 = v_f32_sel_eq_i32_b(lanes, le0, w0.v1, (float64)0.0f);
                            float64 p01 = v_f32_sel_eq_i32_b(lanes, le0, w0.v2, (float64)0.0f);
                            float64 p10 = v_f32_sel_eq_i32_b(lanes, le0, w1.v1, (float64)0.0f);
                            float64 p11 = v_f32_sel_eq_i32_b(lanes, le0, w1.v2, (float64)0.0f);
                            M15_OR64_X4(p00, p01, p10, p11, c4m, c2m, c1m);
                            const bfloat128 pb00 = v_convert_f32_to_bf16_all_b((float64_pair_t){p00, p00});
                            const bfloat128 pb01 = v_convert_f32_to_bf16_all_b((float64_pair_t){p01, p01});
                            const bfloat128 pb10 = v_convert_f32_to_bf16_all_b((float64_pair_t){p10, p10});
                            const bfloat128 pb11 = v_convert_f32_to_bf16_all_b((float64_pair_t){p11, p11});
                            a0 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 0, q0, k0, s + 0}, o_all, SW_L0CS), pb00, a0);
                            a1 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 1, q0, k0, s + 0}, o_all, SW_L0CS), pb01, a1);
                            a0 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 0, q0, k0, s + 1}, o_all, SW_L0CS), pb10, a0);
                            a1 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 1, q0, k0, s + 1}, o_all, SW_L0CS), pb11, a1);
                        }
                        if (s < ns) {
                            const float64_pair_t wp = v_convert_bf16_to_f32_all_b(m15_smg_w[s * 32 + h]);
                            float64 p0 = v_f32_sel_eq_i32_b(lanes, le0, wp.v1, (float64)0.0f);
                            float64 p1 = v_f32_sel_eq_i32_b(lanes, le0, wp.v2, (float64)0.0f);
                            M15_OR64_X2(p0, p1, c4m, c2m, c1m);
                            const bfloat128 pb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){p0, p0});
                            const bfloat128 pb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){p1, p1});
                            a0 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 0, q0, k0, s}, o_all, SW_L0CS), pb0, a0);
                            a1 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 1, q0, k0, s}, o_all, SW_L0CS), pb1, a1);
                        }
                        const bfloat128 y0 = a0 * v_bf16_ld_tnsr_b((int5){h << 7, tb + 0, 0, 0, 0}, g_sig, SW_L0CS);
                        const bfloat128 y1 = a1 * v_bf16_ld_tnsr_b((int5){h << 7, tb + 1, 0, 0, 0}, g_sig, SW_L0CS);
                        m15_smg_buf[0][h] = y0; m15_smg_buf[1][h] = y1;
                        mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                        mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                    }
                    const bfloat128 mxs[2] = {mx0, mx1};
                    #pragma loop_unroll(2)
                    for (int r = 0; r < 2; ++r) {
                        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mxs[r]);
                        const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                        const float64 inv_s = m15_recip_fast64(sc_v);
                        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
                        v_f32_st_tnsr((int5){0, tb + r, 0, 0, 0}, o_sc, sc_v);
                        for (int h = 0; h < 32; h += 4) {
                            v_f8_st_tnsr((int5){(h + 0) << 7, tb + r, 0, 0, 0}, o_f8,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_smg_buf[r][h+0]*inv_b, m15_smg_buf[r][h+1]*inv_b}, SW_LINEAR|SW_RHNE|SW_CLIP_FP));
                            v_f8_st_tnsr((int5){(h + 2) << 7, tb + r, 0, 0, 0}, o_f8,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_smg_buf[r][h+2]*inv_b, m15_smg_buf[r][h+3]*inv_b}, SW_LINEAR|SW_RHNE|SW_CLIP_FP));
                        }
                    }
                } else {
                    for (int r = 0; r < nb; ++r) {
                        const int t = tb + r;
                        const int is_odd = t & 1;
                        const int ln = (t - t_base) >> 1;
                        bfloat128 mx0 = 0, mx1 = 0;
                        for (int h = 0; h < 32; ++h) {
                            const int k0 = h >> 4, q0 = h & 15;
                            bfloat128 acc = 0;
                            for (int s = 0; s < ns; ++s) {
                                const float64_pair_t wp = v_convert_bf16_to_f32_all_b(m15_smg_w[s * 32 + h]);
                                const float64 ps = m15_smg_bcast_lane(is_odd ? wp.v2 : wp.v1, ln, lanes);
                                const bfloat128 pb = v_convert_f32_to_bf16_all_b((float64_pair_t){ps, ps});
                                acc = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, t, q0, k0, s}, o_all, SW_L0CS), pb, acc);
                            }
                            const bfloat128 yb = acc * v_bf16_ld_tnsr_b((int5){h << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                            m15_smg_buf[0][h] = yb;
                            if (h & 1) mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(yb));
                            else       mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
                        }
                        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
                        const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                        const float64 inv_s = m15_recip_fast64(sc_v);
                        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
                        v_f32_st_tnsr((int5){0, t, 0, 0, 0}, o_sc, sc_v);
                        for (int h = 0; h < 32; h += 4) {
                            v_f8_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, o_f8,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_smg_buf[0][h+0]*inv_b, m15_smg_buf[0][h+1]*inv_b}, SW_LINEAR|SW_RHNE|SW_CLIP_FP));
                            v_f8_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, o_f8,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){m15_smg_buf[0][h+2]*inv_b, m15_smg_buf[0][h+3]*inv_b}, SW_LINEAR|SW_RHNE|SW_CLIP_FP));
                        }
                    }
                }
            }
            t0 = t_lim;
            continue;
        }
        for (int tb = t0; tb < t_lim; tb += 2) {
            int nb = t_lim - tb;
            if (nb > 2) nb = 2;
            if (nb == 2 && ((tb & 1) == 0)) {
                bfloat128 mx0 = 0, mx1 = 0;
                #pragma loop_unroll(1)
                for (int h = 0; h < 32; ++h) {
                    const int k0 = h >> 4, q0 = h & 15;
                    float64 mme = neg_inf, mmo = neg_inf;
                    for (int s = 0; s < ns; ++s) {
                        const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                            v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                        mme = v_f32_max_b(mme, mv.v1);
                        mmo = v_f32_max_b(mmo, mv.v2);
                    }
                    float64 se = (float64)0.0f, so = (float64)0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                            v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                        const float64_pair_t lv = v_convert_bf16_to_f32_all_b(
                            v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, l_all));
                        const float64 we = v_f32_sel_grt_f32_b(mv.v1, neg_grd,
                            v_f32_sel_grt_f32_b(lv.v1, (float64)0.0f,
                                m15_exp2_le0_64((mv.v1 - mme) * log2e) * m15_recip_fast64(v_f32_max_b(lv.v1, (float64)1.0e-30f)),
                                (float64)0.0f), (float64)0.0f);
                        const float64 wo = v_f32_sel_grt_f32_b(mv.v2, neg_grd,
                            v_f32_sel_grt_f32_b(lv.v2, (float64)0.0f,
                                m15_exp2_le0_64((mv.v2 - mmo) * log2e) * m15_recip_fast64(v_f32_max_b(lv.v2, (float64)1.0e-30f)),
                                (float64)0.0f), (float64)0.0f);
                        M15_SMG_PE(s) = we;
                        M15_SMG_PO(s) = wo;
                        se += we;
                        so += wo;
                    }
                    const float64 ise = v_f32_sel_grt_f32_b(se, (float64)0.0f, m15_recip_fast64(v_f32_max_b(se, (float64)1.0e-30f)), (float64)0.0f);
                    const float64 iso = v_f32_sel_grt_f32_b(so, (float64)0.0f, m15_recip_fast64(v_f32_max_b(so, (float64)1.0e-30f)), (float64)0.0f);
                    const int le0 = (tb - t_base) >> 1;
                    bfloat128 a0 = 0, a1 = 0;
                    for (int s = 0; s < ns; ++s) {
                        const float64 pe = M15_SMG_PE(s) * ise;
                        const float64 po = M15_SMG_PO(s) * iso;
                        const float64 p0 = m15_smg_bcast_lane(pe, le0, lanes);
                        const float64 p1 = m15_smg_bcast_lane(po, le0, lanes);
                        const bfloat128 pb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){p0, p0});
                        const bfloat128 pb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){p1, p1});
                        a0 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 0, q0, k0, s}, o_all, SW_L0CS), pb0, a0);
                        a1 = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, tb + 1, q0, k0, s}, o_all, SW_L0CS), pb1, a1);
                    }
                    const bfloat128 y0 = a0 * v_bf16_ld_tnsr_b((int5){h << 7, tb + 0, 0, 0, 0}, g_sig, SW_L0CS);
                    const bfloat128 y1 = a1 * v_bf16_ld_tnsr_b((int5){h << 7, tb + 1, 0, 0, 0}, g_sig, SW_L0CS);
                    m15_smg_buf[0][h] = y0; m15_smg_buf[1][h] = y1;
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                    mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                }
                const bfloat128 mxs[2] = {mx0, mx1};
                #pragma loop_unroll(2)
                for (int r = 0; r < 2; ++r) {
                    const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mxs[r]);
                    const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                    const float64 inv_s = m15_recip_fast64(sc_v);
                    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
                    v_f32_st_tnsr((int5){0, tb + r, 0, 0, 0}, o_sc, sc_v);
                    for (int h = 0; h < 32; h += 4) {
                        const bfloat128_pair_t p0 = {m15_smg_buf[r][h + 0] * inv_b, m15_smg_buf[r][h + 1] * inv_b};
                        const bfloat128_pair_t p1 = {m15_smg_buf[r][h + 2] * inv_b, m15_smg_buf[r][h + 3] * inv_b};
                        v_f8_st_tnsr((int5){(h + 0) << 7, tb + r, 0, 0, 0}, o_f8,
                                     v_convert_bf16_to_f8_all_b(p0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                        v_f8_st_tnsr((int5){(h + 2) << 7, tb + r, 0, 0, 0}, o_f8,
                                     v_convert_bf16_to_f8_all_b(p1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                    }
                }
            } else {
                for (int r = 0; r < nb; ++r) {
                    const int t = tb + r;
                    const int is_odd = t & 1;
                    const int ln = (t - t_base) >> 1;
                    bfloat128 mx0 = 0, mx1 = 0;
                    for (int h = 0; h < 32; ++h) {
                        const int k0 = h >> 4, q0 = h & 15;
                        float64 mmv = neg_inf;
                        for (int s = 0; s < ns; ++s) {
                            const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                                v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                            mmv = v_f32_max_b(mmv, is_odd ? mv.v2 : mv.v1);
                        }
                        float64 sw = (float64)0.0f;
                        for (int s = 0; s < ns; ++s) {
                            const float64_pair_t mv = v_convert_bf16_to_f32_all_b(
                                v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, m_all));
                            const float64_pair_t lv = v_convert_bf16_to_f32_all_b(
                                v_bf16_ld_tnsr_b((int5){t_base, q0, k0, s, 0}, l_all));
                            const float64 m1 = is_odd ? mv.v2 : mv.v1;
                            const float64 l1 = is_odd ? lv.v2 : lv.v1;
                            const float64 w = v_f32_sel_grt_f32_b(m1, neg_grd,
                                v_f32_sel_grt_f32_b(l1, (float64)0.0f,
                                    m15_exp2_le0_64((m1 - mmv) * log2e) * m15_recip_fast64(v_f32_max_b(l1, (float64)1.0e-30f)),
                                    (float64)0.0f), (float64)0.0f);
                            M15_SMG_PE(s) = w;
                            sw += w;
                        }
                        const float64 isw = v_f32_sel_grt_f32_b(sw, (float64)0.0f, m15_recip_fast64(v_f32_max_b(sw, (float64)1.0e-30f)), (float64)0.0f);
                        bfloat128 acc = 0;
                        for (int s = 0; s < ns; ++s) {
                            const float64 ps = m15_smg_bcast_lane(M15_SMG_PE(s) * isw, ln, lanes);
                            const bfloat128 pb = v_convert_f32_to_bf16_all_b((float64_pair_t){ps, ps});
                            acc = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, t, q0, k0, s}, o_all, SW_L0CS), pb, acc);
                        }
                        const bfloat128 yb = acc * v_bf16_ld_tnsr_b((int5){h << 7, t, 0, 0, 0}, g_sig, SW_L0CS);
                        m15_smg_buf[0][h] = yb;
                        if (h & 1) mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(yb));
                        else       mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
                    }
                    const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
                    const float64 sc_v = (m5_r_max64(v_f32_max_b(mf.v1, mf.v2)) + 1.0e-8f) * (1.0f / 240.0f);
                    const float64 inv_s = m15_recip_fast64(sc_v);
                    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_s, inv_s});
                    v_f32_st_tnsr((int5){0, t, 0, 0, 0}, o_sc, sc_v);
                    for (int h = 0; h < 32; h += 4) {
                        const bfloat128_pair_t p0 = {m15_smg_buf[0][h + 0] * inv_b, m15_smg_buf[0][h + 1] * inv_b};
                        const bfloat128_pair_t p1 = {m15_smg_buf[0][h + 2] * inv_b, m15_smg_buf[0][h + 3] * inv_b};
                        v_f8_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, o_f8,
                                     v_convert_bf16_to_f8_all_b(p0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                        v_f8_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, o_f8,
                                     v_convert_bf16_to_f8_all_b(p1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                    }
                }
            }
        }
        t0 = t_lim;
    }
}
