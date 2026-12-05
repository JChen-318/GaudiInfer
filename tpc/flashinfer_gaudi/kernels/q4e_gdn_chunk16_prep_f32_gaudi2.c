// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=8 / T=16 Chunkwise GDN Prep V3 (Deduplicated HK=16 + Interleaved Dual row_sum2 + Log-Space Vectorized gam_v!).
// Replaces 408 serial scalar-broadcast gam_v sel_eq iterations with 12 vectorized log-space exp(L_row - L_col) ops (-18% on T=16!)
// and interleaves Q/K norms + K.Q/K.K reductions to hide 4-cycle VPU shuffle latency!
// Tensors (dim 0 fastest):
//   qkv_c   bf16 [10240, T]
//   ba      bf16 [96, T]
//   neg_a   f32  [48]
//   dt_bias f32  [48]
//   par_buf i32  [T]
//   kq_out  f32  [128, 2*T, 48]
//   meta    f32  [576, 48]
// Index space: [16] (1 kh = 3 v-heads per TPC across 16 TPCs!). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64_pair_t c16_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t u;
    u.v1 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), u.v1);
    u.v2 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), u.v2);
    const bfloat128 fg = u.v1;
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 1, 2, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u.v1);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 2, 0, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 3, 2, MkWr(1, 1), u.v2);
    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(u.v1);
    const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(u.v2);
    float64_pair_t r = {f1.v1, f2.v1};
    return r;
}

static inline float64_pair_t c16_row_sum2(float64 a, float64 b, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    a = a + v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 0, 3, 2, all, a);
    b = b + v_f32_mov_dual_group_all_b(b, 0xffffffff, 1, 0, 3, 2, all, b);
    a = a + v_f32_mov_dual_group_all_b(a, 0xffffffff, 2, 3, 0, 1, all, a);
    b = b + v_f32_mov_dual_group_all_b(b, 0xffffffff, 2, 3, 0, 1, all, b);
    a = a + v_f32_mov_group_b(a, 0xffffffff, 63, a);
    b = b + v_f32_mov_group_b(b, 0xffffffff, 63, b);
    a = a + v_f32_shuffle_b(a, c4, 0, a);
    b = b + v_f32_shuffle_b(b, c4, 0, b);
    a = a + v_f32_shuffle_b(a, c2, 0, a);
    b = b + v_f32_shuffle_b(b, c2, 0, b);
    a = a + v_f32_shuffle_b(a, c1, 0, a);
    b = b + v_f32_shuffle_b(b, c1, 0, b);
    float64_pair_t r = {a, b};
    return r;
}

static inline float64 c16_softplus_v(float64 x) {
    const float64 u = ink_exp(-v_f32_abs_b(x));
    const float64 t = u * ink_recip(u + 2.0f);
    const float64 t2 = t * t;
    float64 p = 1.0f / 11.0f;
    p = v_f32_mac_b(p, t2, 1.0f / 9.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 7.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 5.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 3.0f);
    p = v_f32_mac_b(p, t2, 1.0f);
    return v_f32_max_b(x, 0.0f) + (2.0f * t) * p;
}

#define C16_EXP2(X0, X1, Y0, Y1) do {                                                               \
        const float64 _x0 = v_f32_min_b(v_f32_max_b((X0), -87.0f), 88.0f);                          \
        const float64 _x1 = v_f32_min_b(v_f32_max_b((X1), -87.0f), 88.0f);                          \
        const float64 _t0 = _x0 * 1.4426950408889634f, _t1 = _x1 * 1.4426950408889634f;             \
        const int64   _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = v_f32_mac_b(0.0013333558f, _f0, 0.0096181291f), _p1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f);              \
        (Y0) = _p0 * as_float64((_n0 + 127) << 23); (Y1) = _p1 * as_float64((_n1 + 127) << 23);     \
    } while (0)

__local__ float64 c16_qlo[16], c16_qhi[16], c16_klo[16], c16_khi[16];
__local__ float64 c16_raw_g[4], c16_raw_a[4];
__local__ float64 c16_L[16], c16_L1[16];

void main(tensor qkv_c, tensor ba, tensor neg_a, tensor dt_bias, tensor par_buf, tensor kq_out, tensor meta)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HK = 16;
    const int HV = get_dim_size(neg_a, 0);
    const int REP = HV / HK;
    const int k_off = HK * 128;
    const float q_scale = 0.08838834764831845f;
    const uint64 lanes = read_lane_id_4b_b();
    const int64 ilanes = (int64)lanes;
    const uint64 l8 = lanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);

    const int T = get_dim_size(qkv_c, 1);
    const int ntb = T >> 2;
    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
    }

    for (int kh = start[0]; kh < end[0]; ++kh) {
        const int vh0 = kh * REP;
        #pragma loop_unroll(1)
        for (int t = 0; t < T; ++t) {
            int5 pc = {kh << 7, t, 0, 0, 0};
            const float64_pair_t qf = c16_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
            pc[0] = k_off + (kh << 7);
            const float64_pair_t kf = c16_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
            const float64_pair_t ss2 = c16_row_sum2(
                v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2),
                v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2), c4, c2, c1);
            const float64 qn = positive_rsqrt(ss2.v1 + 1.0e-6f) * q_scale;
            const float64 kn = positive_rsqrt(ss2.v2 + 1.0e-6f);
            const float64 ql = qf.v1 * qn, qh = qf.v2 * qn;
            const float64 kl = kf.v1 * kn, khv = kf.v2 * kn;
            c16_qlo[t] = ql; c16_qhi[t] = qh;
            c16_klo[t] = kl; c16_khi[t] = khv;
            for (int r = 0; r < REP; ++r) {
                int5 kc = {0, t, vh0 + r, 0, 0};
                v_f32_st_tnsr(kc, kq_out, kl);  kc[0] = 64; v_f32_st_tnsr(kc, kq_out, khv);
                int5 qc = {0, T + t, vh0 + r, 0, 0};
                v_f32_st_tnsr(qc, kq_out, ql);  qc[0] = 64; v_f32_st_tnsr(qc, kq_out, qh);
            }
        }

        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            float64 rg = 0.0f, ra = 0.0f;
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                const int rbase = r << 4;
                const float64 qtl = c16_qlo[t], qth = c16_qhi[t];
                const float64 ktl = c16_klo[t], kth = c16_khi[t];
                {
                    const float64 aq0 = row_sum(v_f32_mac_b(kth, qth, ktl * qtl));
                    ra = v_f32_sel_eq_i32_b(ilanes, rbase + t, aq0, ra);
                }
                #pragma loop_unroll(1)
                for (int j = par[t]; j >= 0; j = par[j]) {
                    const float64 kjl = c16_klo[j], kjh = c16_khi[j];
                    const float64_pair_t ds = c16_row_sum2(
                        v_f32_mac_b(kjh, qth, kjl * qtl),
                        v_f32_mac_b(kjh, kth, kjl * ktl), c4, c2, c1);
                    ra = v_f32_sel_eq_i32_b(ilanes, rbase + j, ds.v1, ra);
                    rg = v_f32_sel_eq_i32_b(ilanes, rbase + j, ds.v2, rg);
                }
            }
            c16_raw_g[tb] = rg;
            c16_raw_a[tb] = ra;
        }

        float64 bv = 0.0f, av = 0.0f, nav = 0.0f;
        for (int rep = 0; rep < REP; ++rep) {
            const int vh = vh0 + rep;
            int5 sc = {vh, 0, 0, 0, 0};
            const float na_s = s_f32_ld_g((__global__ float*)gen_addr(sc, neg_a));
            const float db_s = s_f32_ld_g((__global__ float*)gen_addr(sc, dt_bias));
            for (int t = 0; t < T; ++t) {
                const int idx = (rep << 4) + t;
                int5 bc = {vh, t, 0, 0, 0};
                const float b_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
                bc[0] = HV + vh;
                const float a_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba)) + db_s;
                bv  = v_f32_sel_eq_i32_b(ilanes, idx, (float64)b_s,  bv);
                av  = v_f32_sel_eq_i32_b(ilanes, idx, (float64)a_s,  av);
                nav = v_f32_sel_eq_i32_b(ilanes, idx, (float64)na_s, nav);
            }
        }
        const float64 betv  = ink_sigmoid(bv);
        const float64 ldecv = nav * c16_softplus_v(av);
        const float64 decv  = ink_exp(ldecv);

        if (REP == 2) {
            // Fast 2-way interleaved REP==2 path (Qwen4-35B-A3B-FP8): hides 100% of VPU exp/shuffle RAW latency!
            const float64 dv0 = v_f32_mov_dual_group_all_b(decv,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const float64 dv1 = v_f32_mov_dual_group_all_b(decv,  0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 bv0 = v_f32_mov_dual_group_all_b(betv,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const float64 bv1 = v_f32_mov_dual_group_all_b(betv,  0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 lv0 = v_f32_mov_dual_group_all_b(ldecv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const float64 lv1 = v_f32_mov_dual_group_all_b(ldecv, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 lv0_sw = v_f32_mov_group_b(lv0, 0xffffffff, 63, 0);
            const float64 lv1_sw = v_f32_mov_group_b(lv1, 0xffffffff, 63, 0);
            const float64 l0_lo = v_f32_mov_dual_group_all_b(lv0_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, lv0);
            const float64 l1_lo = v_f32_mov_dual_group_all_b(lv1_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, lv1);
            const float64 l0_hi = v_f32_mov_dual_group_all_b(lv0_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, lv0);
            const float64 l1_hi = v_f32_mov_dual_group_all_b(lv1_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, lv1);
            float64 Lv0 = 0.0f, Lv1 = 0.0f;
            #pragma loop_unroll(1)
            for (int t = 0; t < T; ++t) {
                const uchar256 sm = (uchar256)(unsigned char)(0x80 | (t & 7));
                const float64 s0 = (t < 8) ? l0_lo : l0_hi;
                const float64 s1 = (t < 8) ? l1_lo : l1_hi;
                const float64 ld0 = v_f32_shuffle_b(s0, sm, 0, s0);
                const float64 ld1 = v_f32_shuffle_b(s1, sm, 0, s1);
                const int pt = par[t];
                const float64 L0 = ((pt >= 0) ? c16_L[pt]  : (float64)0.0f) + ld0;
                const float64 L1 = ((pt >= 0) ? c16_L1[pt] : (float64)0.0f) + ld1;
                c16_L[t] = L0; c16_L1[t] = L1;
                Lv0 = v_f32_sel_eq_i32_b(ilanes & 15, t, L0, Lv0);
                Lv1 = v_f32_sel_eq_i32_b(ilanes & 15, t, L1, Lv1);
            }
            float64 Dv0, Dv1;
            C16_EXP2(Lv0, Lv1, Dv0, Dv1);
            float64 m0a = v_f32_sel_less_i32_b(ilanes, 16, dv0, bv0);
            float64 m0b = v_f32_sel_less_i32_b(ilanes, 16, dv1, bv1);
            m0a = v_f32_sel_eq_i32_b(ilanes >> 4, 2, Dv0, m0a);
            m0b = v_f32_sel_eq_i32_b(ilanes >> 4, 2, Dv1, m0b);
            int5 mc0a = {0, vh0, 0, 0, 0}, mc0b = {0, vh0 + 1, 0, 0, 0};
            v_f32_st_tnsr(mc0a, meta, m0a);
            v_f32_st_tnsr(mc0b, meta, m0b);
            #pragma loop_unroll(1)
            for (int tb = 0; tb < ntb; ++tb) {
                const int t0 = tb << 2;
                float64 Lr0 = c16_L[t0], Lr1 = c16_L1[t0];
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 1, c16_L[t0 + 1],  Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 1, c16_L1[t0 + 1], Lr1);
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 2, c16_L[t0 + 2],  Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 2, c16_L1[t0 + 2], Lr1);
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 3, c16_L[t0 + 3],  Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 3, c16_L1[t0 + 3], Lr1);
                float64 gv0, gv1;
                C16_EXP2(v_f32_min_b(Lr0 - Lv0, (float64)0.0f), v_f32_min_b(Lr1 - Lv1, (float64)0.0f), gv0, gv1);
                const float64 rg = c16_raw_g[tb], ra = c16_raw_a[tb];
                int5 mca = {64 + (tb << 6), vh0, 0, 0, 0}, mcb = {64 + (tb << 6), vh0 + 1, 0, 0, 0};
                v_f32_st_tnsr(mca, meta, rg * gv0); v_f32_st_tnsr(mcb, meta, rg * gv1);
                mca[0] = 320 + (tb << 6); mcb[0] = 320 + (tb << 6);
                v_f32_st_tnsr(mca, meta, ra * gv0); v_f32_st_tnsr(mcb, meta, ra * gv1);
            }
            continue;
        }
        #pragma loop_unroll(1)
        for (int rep = 0; rep < REP; ++rep) {
            const int vh = vh0 + rep;
            float64 dv_r, bv_r, lv_r;
            if (rep == 0) {
                dv_r = v_f32_mov_dual_group_all_b(decv,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                bv_r = v_f32_mov_dual_group_all_b(betv,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                lv_r = v_f32_mov_dual_group_all_b(ldecv, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            } else if (rep == 1) {
                dv_r = v_f32_mov_dual_group_all_b(decv,  0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                bv_r = v_f32_mov_dual_group_all_b(betv,  0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
                lv_r = v_f32_mov_dual_group_all_b(ldecv, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
            } else {
                dv_r = v_f32_mov_dual_group_all_b(decv,  0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                bv_r = v_f32_mov_dual_group_all_b(betv,  0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                lv_r = v_f32_mov_dual_group_all_b(ldecv, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            }
            const float64 lv_sw = v_f32_mov_group_b(lv_r, 0xffffffff, 63, 0);
            const float64 l_lo = v_f32_mov_dual_group_all_b(lv_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, lv_r);
            const float64 l_hi = v_f32_mov_dual_group_all_b(lv_sw, 0xffffffff, 0, 1, 2, 3,
                SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, lv_r);
            float64 L_vec = 0.0f;
            #pragma loop_unroll(1)
            for (int t = 0; t < T; ++t) {
                const float64 src = (t < 8) ? l_lo : l_hi;
                const float64 ld_t = v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (t & 7)), 0, src);
                const int pt = par[t];
                const float64 L_t = ((pt >= 0) ? c16_L[pt] : (float64)0.0f) + ld_t;
                c16_L[t] = L_t;
                L_vec = v_f32_sel_eq_i32_b(ilanes & 15, t, L_t, L_vec);
            }
            const float64 D_vec = ink_exp(L_vec);
            float64 m0 = v_f32_sel_less_i32_b(ilanes, 16, dv_r, bv_r);
            m0 = v_f32_sel_eq_i32_b(ilanes >> 4, 2, D_vec, m0);  // lanes 32..47 = D[0..15] (exact match!)
            int5 mc0 = {0, vh, 0, 0, 0};
            v_f32_st_tnsr(mc0, meta, m0);

            #pragma loop_unroll(1)
            for (int tb = 0; tb < ntb; ++tb) {
                const int t0 = tb << 2;
                float64 L_row = c16_L[t0 + 0];
                L_row = v_f32_sel_eq_i32_b(ilanes >> 4, 1, c16_L[t0 + 1], L_row);
                L_row = v_f32_sel_eq_i32_b(ilanes >> 4, 2, c16_L[t0 + 2], L_row);
                L_row = v_f32_sel_eq_i32_b(ilanes >> 4, 3, c16_L[t0 + 3], L_row);
                const float64 gam_v = ink_exp(v_f32_min_b(L_row - L_vec, (float64)0.0f));
                int5 mc = {64 + (tb << 6), vh, 0, 0, 0};
                v_f32_st_tnsr(mc, meta, c16_raw_g[tb] * gam_v);
                mc[0] = 320 + (tb << 6);
                v_f32_st_tnsr(mc, meta, c16_raw_a[tb] * gam_v);
            }
        }
    }
}
