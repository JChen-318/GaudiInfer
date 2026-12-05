// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused Ultra-Fast Zero-Spill 2-Token Order-Packed Top-10 MoE Router + VLM Histogram!
// Packs (order-preserving score, 511 - expert_id) into int32 -> HALF the 64-lane reductions!
// Keeps ka0..7, kb0..7, oka, okb, tma, tmb in VRF (24/40 regs -> ZERO compiler spills!) & rth_hv[8] in VLM!
// Tensors (dim 0 fastest):
//   logits   bf16 [1792, T]   (uses cols 0..511)
//   w_sint   f32  [1792+]     (interleaved F32 weight scales from fp8_w_sint_)
//   x_sc     f32  [64, T]     (per-token FP8 activation scale from q4e_hc_mix_q8)
//   valid_t  i32  [1]
//   idx      i32  [10, T]
//   rw       f32  [10, T]
//   hist     i32  [512, 24]   (per-TPC expert counts for q4e_pf_rplan_vec)
// Index space: [24]. Params: use_f8s (i32: 0 = BF16 logits, 1 = rescale by w_sint * x_sc).
#include "ink_math_gaudi2.h"

__local__ int64   rth_hv[8];
__local__ float64 rth_ws[8];

#define RTH_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define RTH_IMAX64_2(XA, XB, C4, C2, C1) do {                                                        \
        (XA) = v_i32_max_b((XA), v_i32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, (XA))); \
        (XB) = v_i32_max_b((XB), v_i32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, (XB))); \
        (XA) = v_i32_max_b((XA), v_i32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, (XA))); \
        (XB) = v_i32_max_b((XB), v_i32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, (XB))); \
        (XA) = v_i32_max_b((XA), v_i32_mov_group_b((XA), 0xffffffff, 63, (XA)));                     \
        (XB) = v_i32_max_b((XB), v_i32_mov_group_b((XB), 0xffffffff, 63, (XB)));                     \
        (XA) = v_i32_max_b((XA), v_i32_shuffle_b((XA), (C4), 0, (XA)));                              \
        (XB) = v_i32_max_b((XB), v_i32_shuffle_b((XB), (C4), 0, (XB)));                              \
        (XA) = v_i32_max_b((XA), v_i32_shuffle_b((XA), (C2), 0, (XA)));                              \
        (XB) = v_i32_max_b((XB), v_i32_shuffle_b((XB), (C2), 0, (XB)));                              \
        (XA) = v_i32_max_b((XA), v_i32_shuffle_b((XA), (C1), 0, (XA)));                              \
        (XB) = v_i32_max_b((XB), v_i32_shuffle_b((XB), (C1), 0, (XB)));                              \
    } while (0)

#define RTH_SUM64_2(XA, XB, C4, C2, C1) do {                                                         \
        (XA) += v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, (XA));          \
        (XB) += v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, (XB));          \
        (XA) += v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, (XA));          \
        (XB) += v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, (XB));          \
        (XA) += v_f32_mov_group_b((XA), 0xffffffff, 63, (XA));                                       \
        (XB) += v_f32_mov_group_b((XB), 0xffffffff, 63, (XB));                                       \
        (XA) += v_f32_shuffle_b((XA), (C4), 0, (XA));                                                \
        (XB) += v_f32_shuffle_b((XB), (C4), 0, (XB));                                                \
        (XA) += v_f32_shuffle_b((XA), (C2), 0, (XA));                                                \
        (XB) += v_f32_shuffle_b((XB), (C2), 0, (XB));                                                \
        (XA) += v_f32_shuffle_b((XA), (C1), 0, (XA));                                                \
        (XB) += v_f32_shuffle_b((XB), (C1), 0, (XB));                                                \
    } while (0)

static inline int64 rth_imax64_1(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c4, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c2, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 rth_sum64_1(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, RTH_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, RTH_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 rth_exp1(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 q = 0.0013333558f;
    q = v_f32_mac_b(q, f, 0.0096181291f);
    q = v_f32_mac_b(q, f, 0.0555041087f);
    q = v_f32_mac_b(q, f, 0.2402265070f);
    q = v_f32_mac_b(q, f, 0.6931471806f);
    q = v_f32_mac_b(q, f, 1.0f);
    return q * as_float64((n + 127) << 23);
}

static inline int64 rth_pack_key(float64 f, int64 rev_e) {
    const int64 u = as_int64(f + 0.0f);
    const int64 ord = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (ord & (int64)0xfffffc00) | rev_e;
}

static inline float64 rth_key_to_f32(int64 key) {
    const int64 hi = key & (int64)0xfffffc00;
    const int64 u  = hi ^ ((hi >> 31) & (int64)0x7ffffc00);
    return as_float64(u);
}

void main(tensor logits, tensor w_sint, tensor x_sc, tensor valid_t,
          tensor idx, tensor rw, tensor hist, int use_f8s)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(logits, 1);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;

    const int64 ulanes = (int64)read_lane_id_4b_b();
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    if (use_f8s) {
        for (int s = 0; s < 8; ++s) {
            int5 sc = {s << 6, 0, 0, 0, 0};
            rth_ws[s] = v_f32_ld_tnsr_b(sc, w_sint);
        }
    }

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int s = 0; s < 8; ++s) rth_hv[s] = (int64)0;

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;

        int t = t0;
        #pragma loop_unroll(1)
        for (; t + 1 < t1; t += 2) {
            int5 ca0 = {0, t, 0, 0, 0},   ca1 = {128, t, 0, 0, 0},   ca2 = {256, t, 0, 0, 0},   ca3 = {384, t, 0, 0, 0};
            int5 cb0 = {0, t+1, 0, 0, 0}, cb1 = {128, t+1, 0, 0, 0}, cb2 = {256, t+1, 0, 0, 0}, cb3 = {384, t+1, 0, 0, 0};
            const float64_pair_t fa01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca0, logits, SW_L0CS));
            const float64_pair_t fa23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca1, logits, SW_L0CS));
            const float64_pair_t fa45 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca2, logits, SW_L0CS));
            const float64_pair_t fa67 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca3, logits, SW_L0CS));
            const float64_pair_t fb01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cb0, logits, SW_L0CS));
            const float64_pair_t fb23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cb1, logits, SW_L0CS));
            const float64_pair_t fb45 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cb2, logits, SW_L0CS));
            const float64_pair_t fb67 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cb3, logits, SW_L0CS));

            float64 pa0 = fa01.v1, pa1 = fa01.v2, pa2 = fa23.v1, pa3 = fa23.v2;
            float64 pa4 = fa45.v1, pa5 = fa45.v2, pa6 = fa67.v1, pa7 = fa67.v2;
            float64 pb0 = fb01.v1, pb1 = fb01.v2, pb2 = fb23.v1, pb3 = fb23.v2;
            float64 pb4 = fb45.v1, pb5 = fb45.v2, pb6 = fb67.v1, pb7 = fb67.v2;
            if (use_f8s) {
                const float xa = s_f32_ld_g((__global__ float*)gen_addr(ca0, x_sc));
                const float xb = s_f32_ld_g((__global__ float*)gen_addr(cb0, x_sc));
                pa0 *= rth_ws[0] * xa; pa1 *= rth_ws[1] * xa; pa2 *= rth_ws[2] * xa; pa3 *= rth_ws[3] * xa;
                pa4 *= rth_ws[4] * xa; pa5 *= rth_ws[5] * xa; pa6 *= rth_ws[6] * xa; pa7 *= rth_ws[7] * xa;
                pb0 *= rth_ws[0] * xb; pb1 *= rth_ws[1] * xb; pb2 *= rth_ws[2] * xb; pb3 *= rth_ws[3] * xb;
                pb4 *= rth_ws[4] * xb; pb5 *= rth_ws[5] * xb; pb6 *= rth_ws[6] * xb; pb7 *= rth_ws[7] * xb;
            }

            const int64 re0 = (int64)511 - (ulanes << 1);
            const int64 re1 = re0 - (int64)1;
            int64 ka0 = rth_pack_key(pa0, re0),               ka1 = rth_pack_key(pa1, re1);
            int64 ka2 = rth_pack_key(pa2, re0 - (int64)128),  ka3 = rth_pack_key(pa3, re1 - (int64)128);
            int64 ka4 = rth_pack_key(pa4, re0 - (int64)256),  ka5 = rth_pack_key(pa5, re1 - (int64)256);
            int64 ka6 = rth_pack_key(pa6, re0 - (int64)384),  ka7 = rth_pack_key(pa7, re1 - (int64)384);
            int64 kb0 = rth_pack_key(pb0, re0),               kb1 = rth_pack_key(pb1, re1);
            int64 kb2 = rth_pack_key(pb2, re0 - (int64)128),  kb3 = rth_pack_key(pb3, re1 - (int64)128);
            int64 kb4 = rth_pack_key(pb4, re0 - (int64)256),  kb5 = rth_pack_key(pb5, re1 - (int64)256);
            int64 kb6 = rth_pack_key(pb6, re0 - (int64)384),  kb7 = rth_pack_key(pb7, re1 - (int64)384);

            int64 oka = (int64)0, okb = (int64)0;
            int64 tma = (int64)0, tmb = (int64)0;
            const int64 kmin = (int64)0x80000000;

            #pragma loop_unroll(1)
            for (int k = 0; k < 10; ++k) {
                int64 ma = v_i32_max_b(v_i32_max_b(v_i32_max_b(ka0, ka1), v_i32_max_b(ka2, ka3)),
                                       v_i32_max_b(v_i32_max_b(ka4, ka5), v_i32_max_b(ka6, ka7)));
                int64 mb = v_i32_max_b(v_i32_max_b(v_i32_max_b(kb0, kb1), v_i32_max_b(kb2, kb3)),
                                       v_i32_max_b(v_i32_max_b(kb4, kb5), v_i32_max_b(kb6, kb7)));
                RTH_IMAX64_2(ma, mb, c4, c2, c1);
                if (k == 0) { tma = ma; tmb = mb; }

                oka = v_i32_sel_eq_i32_b(ulanes, (int64)k, ma, oka);
                okb = v_i32_sel_eq_i32_b(ulanes, (int64)k, mb, okb);

                ka0 = v_i32_sel_eq_i32_b(ka0, ma, kmin, ka0); kb0 = v_i32_sel_eq_i32_b(kb0, mb, kmin, kb0);
                ka1 = v_i32_sel_eq_i32_b(ka1, ma, kmin, ka1); kb1 = v_i32_sel_eq_i32_b(kb1, mb, kmin, kb1);
                ka2 = v_i32_sel_eq_i32_b(ka2, ma, kmin, ka2); kb2 = v_i32_sel_eq_i32_b(kb2, mb, kmin, kb2);
                ka3 = v_i32_sel_eq_i32_b(ka3, ma, kmin, ka3); kb3 = v_i32_sel_eq_i32_b(kb3, mb, kmin, kb3);
                ka4 = v_i32_sel_eq_i32_b(ka4, ma, kmin, ka4); kb4 = v_i32_sel_eq_i32_b(kb4, mb, kmin, kb4);
                ka5 = v_i32_sel_eq_i32_b(ka5, ma, kmin, ka5); kb5 = v_i32_sel_eq_i32_b(kb5, mb, kmin, kb5);
                ka6 = v_i32_sel_eq_i32_b(ka6, ma, kmin, ka6); kb6 = v_i32_sel_eq_i32_b(kb6, mb, kmin, kb6);
                ka7 = v_i32_sel_eq_i32_b(ka7, ma, kmin, ka7); kb7 = v_i32_sel_eq_i32_b(kb7, mb, kmin, kb7);

                int64 bea = (int64)511 - (ma & (int64)0x3ff);
                int64 beb = (int64)511 - (mb & (int64)0x3ff);
                #pragma loop_unroll(8)
                for (int s = 0; s < 8; ++s) {
                    int64 hv = rth_hv[s];
                    hv += v_i32_sel_eq_i32_b(ulanes, bea, (int64)1, (int64)0);
                    hv += v_i32_sel_eq_i32_b(ulanes, beb, (int64)1, (int64)0);
                    rth_hv[s] = hv;
                    bea -= (int64)64; beb -= (int64)64;
                }
            }

            const float64 ova = rth_key_to_f32(oka), ovb = rth_key_to_f32(okb);
            const float64 maxa = rth_key_to_f32(tma), maxb = rth_key_to_f32(tmb);
            const float64 lane_f = v_convert_i32_to_f32_b(ulanes, 0);
            const float64 owa = v_f32_sel_less_f32_b(lane_f, 10.0f, rth_exp1(ova - maxa), 0.0f);
            const float64 owb = v_f32_sel_less_f32_b(lane_f, 10.0f, rth_exp1(ovb - maxb), 0.0f);
            float64 sa = owa, sb = owb;
            RTH_SUM64_2(sa, sb, c4, c2, c1);
            const float64 wna = owa * ink_recip(sa);
            const float64 wnb = owb * ink_recip(sb);
            const float64_pair_t wpa = {wna, wna}, wpb = {wnb, wnb};
            v_i32_st_tnsr_partial(ca0, idx, (int64)511 - (oka & (int64)0x3ff), 9, 0);
            v_f32_st_tnsr_partial(ca0, rw,  v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpa)).v1, 9, 0);
            v_i32_st_tnsr_partial(cb0, idx, (int64)511 - (okb & (int64)0x3ff), 9, 0);
            v_f32_st_tnsr_partial(cb0, rw,  v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpb)).v1, 9, 0);
        }
        if (t < t1) {
            int5 ca0 = {0, t, 0, 0, 0}, ca1 = {128, t, 0, 0, 0}, ca2 = {256, t, 0, 0, 0}, ca3 = {384, t, 0, 0, 0};
            const float64_pair_t fa01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca0, logits, SW_L0CS));
            const float64_pair_t fa23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca1, logits, SW_L0CS));
            const float64_pair_t fa45 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca2, logits, SW_L0CS));
            const float64_pair_t fa67 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca3, logits, SW_L0CS));
            float64 pa0 = fa01.v1, pa1 = fa01.v2, pa2 = fa23.v1, pa3 = fa23.v2;
            float64 pa4 = fa45.v1, pa5 = fa45.v2, pa6 = fa67.v1, pa7 = fa67.v2;
            if (use_f8s) {
                const float xa = s_f32_ld_g((__global__ float*)gen_addr(ca0, x_sc));
                pa0 *= rth_ws[0] * xa; pa1 *= rth_ws[1] * xa; pa2 *= rth_ws[2] * xa; pa3 *= rth_ws[3] * xa;
                pa4 *= rth_ws[4] * xa; pa5 *= rth_ws[5] * xa; pa6 *= rth_ws[6] * xa; pa7 *= rth_ws[7] * xa;
            }
            const int64 re0 = (int64)511 - (ulanes << 1);
            const int64 re1 = re0 - (int64)1;
            int64 ka0 = rth_pack_key(pa0, re0),               ka1 = rth_pack_key(pa1, re1);
            int64 ka2 = rth_pack_key(pa2, re0 - (int64)128),  ka3 = rth_pack_key(pa3, re1 - (int64)128);
            int64 ka4 = rth_pack_key(pa4, re0 - (int64)256),  ka5 = rth_pack_key(pa5, re1 - (int64)256);
            int64 ka6 = rth_pack_key(pa6, re0 - (int64)384),  ka7 = rth_pack_key(pa7, re1 - (int64)384);
            int64 oka = (int64)0, tma = (int64)0;
            const int64 kmin = (int64)0x80000000;
            #pragma loop_unroll(1)
            for (int k = 0; k < 10; ++k) {
                const int64 ma = rth_imax64_1(v_i32_max_b(v_i32_max_b(v_i32_max_b(ka0, ka1), v_i32_max_b(ka2, ka3)),
                                                          v_i32_max_b(v_i32_max_b(ka4, ka5), v_i32_max_b(ka6, ka7))), c4, c2, c1);
                if (k == 0) tma = ma;
                oka = v_i32_sel_eq_i32_b(ulanes, (int64)k, ma, oka);
                ka0 = v_i32_sel_eq_i32_b(ka0, ma, kmin, ka0); ka1 = v_i32_sel_eq_i32_b(ka1, ma, kmin, ka1);
                ka2 = v_i32_sel_eq_i32_b(ka2, ma, kmin, ka2); ka3 = v_i32_sel_eq_i32_b(ka3, ma, kmin, ka3);
                ka4 = v_i32_sel_eq_i32_b(ka4, ma, kmin, ka4); ka5 = v_i32_sel_eq_i32_b(ka5, ma, kmin, ka5);
                ka6 = v_i32_sel_eq_i32_b(ka6, ma, kmin, ka6); ka7 = v_i32_sel_eq_i32_b(ka7, ma, kmin, ka7);
                int64 bea = (int64)511 - (ma & (int64)0x3ff);
                #pragma loop_unroll(8)
                for (int s = 0; s < 8; ++s) {
                    rth_hv[s] += v_i32_sel_eq_i32_b(ulanes, bea, (int64)1, (int64)0);
                    bea -= (int64)64;
                }
            }
            const float64 ova = rth_key_to_f32(oka);
            const float64 maxa = rth_key_to_f32(tma);
            const float64 owa = v_f32_sel_less_f32_b(v_convert_i32_to_f32_b(ulanes, 0), 10.0f, rth_exp1(ova - maxa), 0.0f);
            const float64 wna = owa * ink_recip(rth_sum64_1(owa, c4, c2, c1));
            const float64_pair_t wpa = {wna, wna};
            v_i32_st_tnsr_partial(ca0, idx, (int64)511 - (oka & (int64)0x3ff), 9, 0);
            v_f32_st_tnsr_partial(ca0, rw,  v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpa)).v1, 9, 0);
        }

        for (int s = 0; s < 8; ++s) {
            int5 hc = {s << 6, tid, 0, 0, 0};
            v_i32_st_tnsr(hc, hist, rth_hv[s]);
        }
    }
}
