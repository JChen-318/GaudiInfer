// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill 24-TPC ZERO-SPILL 2-Token DG-Packed Top-8-of-256 MoE Router + VRF Histogram!
// 2 tokens live simultaneously (~21 VRF regs <= 40 VRF -> ZERO VLM spills!) with 2-way interleaved IMAX64 & EXP2!
// Tensors (dim 0 fastest):
//   logits   bf16 [>=256, T]  (uses cols 0..255)
//   w_sint   f32  [>=256]     (interleaved F32 weight scales; only read when use_f8s != 0)
//   x_sc     f32  [64, T]     (per-token FP8 activation scale; only read when use_f8s != 0)
//   valid_t  i32  [1]
//   idx      i32  [8, T]
//   rw       f32  [8, T]
//   hist     i32  [256, 24]
// Index space: [24]. Params: use_f8s (i32).
#include "ink_math_gaudi2.h"

__local__ float64 r256h_ws[4];

#define R256H_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// 2-token DG-packed IMAX64: packs 2 tokens into DG0 & DG1 of one int64 -> 0 spills & 2x fewer reduce stalls!
#define R256H_IMAX64_2(MA, MB, C4, C2, C1, GRPS) do {                                              \
        (MA) = v_i32_max_b((MA), v_i32_mov_dual_group_all_b((MA), 0xffffffff, 1, 0, 3, 2, R256H_ALL_DG, (MA))); \
        (MB) = v_i32_max_b((MB), v_i32_mov_dual_group_all_b((MB), 0xffffffff, 1, 0, 3, 2, R256H_ALL_DG, (MB))); \
        (MA) = v_i32_max_b((MA), v_i32_mov_dual_group_all_b((MA), 0xffffffff, 2, 3, 0, 1, R256H_ALL_DG, (MA))); \
        (MB) = v_i32_max_b((MB), v_i32_mov_dual_group_all_b((MB), 0xffffffff, 2, 3, 0, 1, R256H_ALL_DG, (MB))); \
        int64 _m2 = v_i32_mov_dual_group_b((MB), 0xffffffff, 0, 1, MkWr(1, 1), (MA));              \
        _m2 = v_i32_max_b(_m2, v_i32_mov_group_b(_m2, 0xffffffff, (GRPS), _m2));                   \
        _m2 = v_i32_max_b(_m2, v_i32_shuffle_b(_m2, (C4), 0, _m2));                                \
        _m2 = v_i32_max_b(_m2, v_i32_shuffle_b(_m2, (C2), 0, _m2));                                \
        _m2 = v_i32_max_b(_m2, v_i32_shuffle_b(_m2, (C1), 0, _m2));                                \
        (MA) = v_i32_mov_dual_group_all_b(_m2, 0xffffffff, 0, 0, 0, 0, R256H_ALL_DG, _m2);         \
        (MB) = v_i32_mov_dual_group_all_b(_m2, 0xffffffff, 1, 1, 1, 1, R256H_ALL_DG, _m2);         \
    } while (0)

#define R256H_EXP2(X0, X1, O0, O1) do {                                                            \
        const float64 _c0 = v_f32_min_b(v_f32_max_b((X0), -87.0f), 88.0f);                         \
        const float64 _c1 = v_f32_min_b(v_f32_max_b((X1), -87.0f), 88.0f);                         \
        const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f;            \
        const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _q0 = v_f32_mac_b(0.0013333558f, _f0, 0.0096181291f);                              \
        float64 _q1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f);                              \
        _q0 = v_f32_mac_b(_q0, _f0, 0.0555041087f); _q1 = v_f32_mac_b(_q1, _f1, 0.0555041087f);    \
        _q0 = v_f32_mac_b(_q0, _f0, 0.2402265070f); _q1 = v_f32_mac_b(_q1, _f1, 0.2402265070f);    \
        _q0 = v_f32_mac_b(_q0, _f0, 0.6931471806f); _q1 = v_f32_mac_b(_q1, _f1, 0.6931471806f);    \
        _q0 = v_f32_mac_b(_q0, _f0, 1.0f);          _q1 = v_f32_mac_b(_q1, _f1, 1.0f);             \
        (O0) = _q0 * as_float64((_n0 + 127) << 23); (O1) = _q1 * as_float64((_n1 + 127) << 23);    \
    } while (0)

static inline int64 r256h_imax64_1(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, R256H_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, R256H_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c4, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c2, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 r256h_sum64_1(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, R256H_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, R256H_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 r256h_exp1(float64 x) {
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

static inline int64 r256h_pack_key(float64 f, int64 rev_e) {
    const int64 u   = as_int64(f + 0.0f);
    const int64 ord = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (ord & (int64)0xffffff00) | rev_e;
}

static inline float64 r256h_key_to_f32(int64 key) {
    const int64 hi = key & (int64)0xffffff00;
    const int64 u  = hi ^ ((hi >> 31) & (int64)0x7fffff00);
    return as_float64(u);
}

#define R256H_LOAD_KEYS(L0, L1, XV, K0, K1, K2, K3) do {                                           \
        const float64_pair_t _f01 = v_convert_bf16_to_f32_all_b((L0));                             \
        const float64_pair_t _f23 = v_convert_bf16_to_f32_all_b((L1));                             \
        float64 _p0 = _f01.v1, _p1 = _f01.v2, _p2 = _f23.v1, _p3 = _f23.v2;                        \
        if (use_f8s) {                                                                             \
            _p0 *= r256h_ws[0] * (XV); _p1 *= r256h_ws[1] * (XV);                                  \
            _p2 *= r256h_ws[2] * (XV); _p3 *= r256h_ws[3] * (XV);                                  \
        }                                                                                          \
        (K0) = r256h_pack_key(_p0, re0); (K1) = r256h_pack_key(_p1, re1);                          \
        (K2) = r256h_pack_key(_p2, re2); (K3) = r256h_pack_key(_p3, re3);                          \
    } while (0)

void main(tensor logits, tensor w_sint, tensor x_sc, tensor valid_t,
          tensor idx, tensor rw, tensor hist, int use_f8s)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(logits, 1);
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
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    if (use_f8s) {
        for (int s = 0; s < 4; ++s) {
            int5 sc = {s << 6, 0, 0, 0, 0};
            r256h_ws[s] = v_f32_ld_tnsr_b(sc, w_sint);
        }
    }

    const int64 kmin = (int64)0x80000000;
    const int64 re0 = (int64)255 - (ulanes << 1);
    const int64 re1 = re0 - (int64)1;
    const int64 re2 = re0 - (int64)128;
    const int64 re3 = re1 - (int64)128;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        int64 hv0 = (int64)0, hv1 = (int64)0, hv2 = (int64)0, hv3 = (int64)0;

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;

        int t = t0;
        if (t + 1 < t1) {
            int5 ca0 = {0, t,     0, 0, 0}, ca1 = {128, t,     0, 0, 0};
            int5 cb0 = {0, t + 1, 0, 0, 0}, cb1 = {128, t + 1, 0, 0, 0};
            bfloat128 la0 = v_bf16_ld_tnsr_b(ca0, logits, SW_L0CS), la1 = v_bf16_ld_tnsr_b(ca1, logits, SW_L0CS);
            bfloat128 lb0 = v_bf16_ld_tnsr_b(cb0, logits, SW_L0CS), lb1 = v_bf16_ld_tnsr_b(cb1, logits, SW_L0CS);
            float64 xa = use_f8s ? v_f32_ld_tnsr_b(ca0, x_sc, SW_L0CS) : (float64)1.0f;
            float64 xb = use_f8s ? v_f32_ld_tnsr_b(cb0, x_sc, SW_L0CS) : (float64)1.0f;

            #pragma loop_unroll(1)
            for (; t + 1 < t1; t += 2) {
                int64 ka0, ka1, ka2, ka3, kb0, kb1, kb2, kb3;
                R256H_LOAD_KEYS(la0, la1, xa, ka0, ka1, ka2, ka3);
                R256H_LOAD_KEYS(lb0, lb1, xb, kb0, kb1, kb2, kb3);

                // Prefetch next 2 tokens BEFORE k-loop? No, defer after k-loop so peak VRF is only ~22 regs (0 spills!)
                int64 oka = (int64)0, okb = (int64)0;
                int64 tma = (int64)0, tmb = (int64)0;

                #pragma loop_unroll(1)
                for (int k = 0; k < 8; ++k) {
                    int64 ma = v_i32_max_b(v_i32_max_b(ka0, ka1), v_i32_max_b(ka2, ka3));
                    int64 mb = v_i32_max_b(v_i32_max_b(kb0, kb1), v_i32_max_b(kb2, kb3));
                    R256H_IMAX64_2(ma, mb, c4, c2, c1, grps_);
                    if (k == 0) { tma = ma; tmb = mb; }

                    oka = v_i32_sel_eq_i32_b(ulanes, (int64)k, ma, oka);
                    okb = v_i32_sel_eq_i32_b(ulanes, (int64)k, mb, okb);

                    ka0 = v_i32_sel_eq_i32_b(ka0, ma, kmin, ka0); kb0 = v_i32_sel_eq_i32_b(kb0, mb, kmin, kb0);
                    ka1 = v_i32_sel_eq_i32_b(ka1, ma, kmin, ka1); kb1 = v_i32_sel_eq_i32_b(kb1, mb, kmin, kb1);
                    ka2 = v_i32_sel_eq_i32_b(ka2, ma, kmin, ka2); kb2 = v_i32_sel_eq_i32_b(kb2, mb, kmin, kb2);
                    ka3 = v_i32_sel_eq_i32_b(ka3, ma, kmin, ka3); kb3 = v_i32_sel_eq_i32_b(kb3, mb, kmin, kb3);

                    int64 bea = (int64)255 - (ma & (int64)0xff), beb = (int64)255 - (mb & (int64)0xff);
                    hv0 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0) + v_i32_sel_eq_i32_b(ulanes, beb, 1, 0);
                    bea -= (int64)64; beb -= (int64)64;
                    hv1 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0) + v_i32_sel_eq_i32_b(ulanes, beb, 1, 0);
                    bea -= (int64)64; beb -= (int64)64;
                    hv2 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0) + v_i32_sel_eq_i32_b(ulanes, beb, 1, 0);
                    bea -= (int64)64; beb -= (int64)64;
                    hv3 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0) + v_i32_sel_eq_i32_b(ulanes, beb, 1, 0);
                }

                // Prefetch next 2 tokens overlapped with EXP2 + SUM + NR + stores (ka..kb dead -> 0 spills!)
                if (t + 3 < t1) {
                    int5 na0 = {0, t + 2, 0, 0, 0}, na1 = {128, t + 2, 0, 0, 0};
                    int5 nb0 = {0, t + 3, 0, 0, 0}, nb1 = {128, t + 3, 0, 0, 0};
                    la0 = v_bf16_ld_tnsr_b(na0, logits, SW_L0CS); la1 = v_bf16_ld_tnsr_b(na1, logits, SW_L0CS);
                    lb0 = v_bf16_ld_tnsr_b(nb0, logits, SW_L0CS); lb1 = v_bf16_ld_tnsr_b(nb1, logits, SW_L0CS);
                    if (use_f8s) {
                        xa = v_f32_ld_tnsr_b(na0, x_sc, SW_L0CS);
                        xb = v_f32_ld_tnsr_b(nb0, x_sc, SW_L0CS);
                    }
                }

                float64 ewa, ewb;
                R256H_EXP2(r256h_key_to_f32(oka) - r256h_key_to_f32(tma),
                           r256h_key_to_f32(okb) - r256h_key_to_f32(tmb), ewa, ewb);
                const float64 owa = v_f32_sel_less_i32_b(ulanes, (int64)8, ewa, 0.0f);
                const float64 owb = v_f32_sel_less_i32_b(ulanes, (int64)8, ewb, 0.0f);
                float64 s2 = v_f32_mov_dual_group_b(owb, 0xffffffff, 0, 1, MkWr(1, 1), owa);
                s2 += v_f32_shuffle_b(s2, c4, 0, s2);
                s2 += v_f32_shuffle_b(s2, c2, 0, s2);
                s2 += v_f32_shuffle_b(s2, c1, 0, s2);
                float64 r2 = as_float64((int64)0x7ef311c3 - as_int64(s2));
                r2 = r2 * (2.0f - s2 * r2);
                r2 = r2 * (2.0f - s2 * r2);
                r2 = r2 * (2.0f - s2 * r2);
                const float64 ra = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 0, 0, 0, 0, R256H_ALL_DG, r2);
                const float64 rb = v_f32_mov_dual_group_all_b(r2, 0xffffffff, 1, 1, 1, 1, R256H_ALL_DG, r2);
                const float64 wna = owa * ra, wnb = owb * rb;
                const float64_pair_t wpa = {wna, wna}, wpb = {wnb, wnb};
                int5 oa = {0, t, 0, 0, 0}, ob = {0, t + 1, 0, 0, 0};
                v_i32_st_tnsr_partial(oa, idx, (int64)255 - (oka & (int64)0xff), 7, 0);
                v_i32_st_tnsr_partial(ob, idx, (int64)255 - (okb & (int64)0xff), 7, 0);
                v_f32_st_tnsr_partial(oa, rw, v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpa)).v1, 7, 0);
                v_f32_st_tnsr_partial(ob, rw, v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpb)).v1, 7, 0);
            }
        }
        #pragma loop_unroll(1)
        for (; t < t1; ++t) {
            int5 ca0 = {0, t, 0, 0, 0}, ca1 = {128, t, 0, 0, 0};
            const float64_pair_t fa01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca0, logits, SW_L0CS));
            const float64_pair_t fa23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ca1, logits, SW_L0CS));
            float64 pa0 = fa01.v1, pa1 = fa01.v2, pa2 = fa23.v1, pa3 = fa23.v2;
            if (use_f8s) {
                const float64 xa = v_f32_ld_tnsr_b(ca0, x_sc, SW_L0CS);
                pa0 *= r256h_ws[0] * xa; pa1 *= r256h_ws[1] * xa; pa2 *= r256h_ws[2] * xa; pa3 *= r256h_ws[3] * xa;
            }
            int64 ka0 = r256h_pack_key(pa0, re0), ka1 = r256h_pack_key(pa1, re1);
            int64 ka2 = r256h_pack_key(pa2, re2), ka3 = r256h_pack_key(pa3, re3);
            int64 oka = (int64)0, tma = (int64)0;
            #pragma loop_unroll(1)
            for (int k = 0; k < 8; ++k) {
                const int64 ma = r256h_imax64_1(v_i32_max_b(v_i32_max_b(ka0, ka1), v_i32_max_b(ka2, ka3)), c4, c2, c1);
                if (k == 0) tma = ma;
                oka = v_i32_sel_eq_i32_b(ulanes, (int64)k, ma, oka);
                ka0 = v_i32_sel_eq_i32_b(ka0, ma, kmin, ka0); ka1 = v_i32_sel_eq_i32_b(ka1, ma, kmin, ka1);
                ka2 = v_i32_sel_eq_i32_b(ka2, ma, kmin, ka2); ka3 = v_i32_sel_eq_i32_b(ka3, ma, kmin, ka3);
                int64 bea = (int64)255 - (ma & (int64)0xff);
                hv0 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0); bea -= (int64)64;
                hv1 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0); bea -= (int64)64;
                hv2 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0); bea -= (int64)64;
                hv3 += v_i32_sel_eq_i32_b(ulanes, bea, 1, 0);
            }
            const float64 ova = r256h_key_to_f32(oka);
            const float64 maxa = r256h_key_to_f32(tma);
            const float64 owa = v_f32_sel_less_i32_b(ulanes, (int64)8, r256h_exp1(ova - maxa), 0.0f);
            const float64 wna = owa * ink_recip(r256h_sum64_1(owa, c4, c2, c1));
            const float64_pair_t wpa = {wna, wna};
            v_i32_st_tnsr_partial(ca0, idx, (int64)255 - (oka & (int64)0xff), 7, 0);
            v_f32_st_tnsr_partial(ca0, rw,  v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpa)).v1, 7, 0);
        }

        int5 hc0 = {0, tid, 0, 0, 0}, hc1 = {64, tid, 0, 0, 0}, hc2 = {128, tid, 0, 0, 0}, hc3 = {192, tid, 0, 0, 0};
        v_i32_st_tnsr(hc0, hist, hv0);
        v_i32_st_tnsr(hc1, hist, hv1);
        v_i32_st_tnsr(hc2, hist, hv2);
        v_i32_st_tnsr(hc3, hist, hv3);
    }
}
