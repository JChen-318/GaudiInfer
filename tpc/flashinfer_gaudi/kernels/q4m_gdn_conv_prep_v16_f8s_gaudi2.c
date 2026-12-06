// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused GDN Q/K Conv1d+SiLU+Rescale+RawSave + Chunk16 Prep (TPCs 0..15)!
// Runs concurrently on TPCs 0..15 while q4e_gdn_conv_v16_tree_f8s runs V-only (cg=32..63) on TPCs 16..23!
// Eliminates Q/K qkv_c SRAM write+reload AND hides 100% of V-conv behind conv_prep + mme:gdn_skq!
// Tensors (dim 0 fastest):
//   0: qkvz_raw  bf16 [12288, T]
//   1: x_sc      f32  [64, T]
//   2: w_sint    f32  [12288]
//   3: conv_in   bf16 [8192, 3]
//   4: conv_w    bf16 [8192, 4]
//   5: ba        bf16 [64, T]
//   6: neg_a     f32  [32]
//   7: dt_bias   f32  [32]
//   8: par_buf   i32  [T]
//   9: conv_raw  bf16 [8192, T]
//  10: kq_out    f32  [128, 2*T, 32]
//  11: meta      f32  [576, 32]
// Index space: [16] (1 kh = 2 v-heads per TPC across TPCs 0..15). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64_pair_t cp16_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t u;
    u.v1 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    u.v2 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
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

static inline float64_pair_t cp16_row_sum2(float64 a, float64 b, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline float64 cp16_softplus_v(float64 x) {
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

#define CP16_SILU2(A0, A1, Y0, Y1) do {                                                             \
        const float64 _c0 = v_f32_max_b(-v_f32_abs_b((A0)), -87.0f), _c1 = v_f32_max_b(-v_f32_abs_b((A1)), -87.0f); \
        const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f;             \
        const int64   _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
        const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = v_f32_mac_b(0.0013333558f, _f0, 0.0096181291f), _p1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f);     \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f);              \
        const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23), _e1 = _p1 * as_float64((_n1 + 127) << 23); \
        const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1;                                           \
        float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)), _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)); \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);                             \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);                             \
        _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);                             \
        (Y0) = (A0) * v_f32_sel_less_f32_b((A0), 0.0f, _e0 * _r0, _r0);                             \
        (Y1) = (A1) * v_f32_sel_less_f32_b((A1), 0.0f, _e1 * _r1, _r1);                             \
    } while (0)

#define CP16_EXP2(X0, X1, Y0, Y1) do {                                                              \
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

__local__ int       cp16_a1[16], cp16_a2[16], cp16_a3[16];
__local__ float     cp16_xsc[16];
__local__ bfloat128 cp16_cbuf[19];
__local__ bfloat128 cp16_qc_b[16];
__local__ float64   cp16_qlo[16], cp16_qhi[16], cp16_klo[16], cp16_khi[16];
__local__ float64   cp16_raw_g[4], cp16_raw_a[4];
__local__ float64   cp16_L0[16], cp16_L1[16];

void main(tensor qkvz_raw, tensor x_sc, tensor w_sint, tensor conv_in, tensor conv_w,
          tensor ba, tensor neg_a, tensor dt_bias, tensor par_buf,
          tensor conv_raw, tensor kq_out, tensor meta)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int HK     = 16;
    const int HV     = get_dim_size(neg_a, 0);
    const int REP    = HV / HK;  // 2
    const int k_off  = HK * 128; // 2048
    const int T      = get_dim_size(conv_raw, 1);
    const int ntb    = (T + 3) >> 2;
    const float q_scale = 0.08838834764831845f;

    const uint64 lanes  = read_lane_id_4b_b();
    const int64  ilanes = (int64)lanes;
    const uint64 l8     = lanes & 7u;
    const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u), c2 = *((uchar256*)&c2u), c1 = *((uchar256*)&c1u);

    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
        int5 xc = {0, t, 0, 0, 0};
        cp16_xsc[t] = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
    }
    for (int t = 0; t < T; ++t) {
        const int a1 = par[t];
        const int a2 = (a1 >= 0) ? par[a1] : (a1 - 1);
        const int a3 = (a2 >= 0) ? par[a2] : (a2 - 1);
        cp16_a1[t] = 3 + a1;
        cp16_a2[t] = 3 + a2;
        cp16_a3[t] = 3 + a3;
    }

    for (int kh = start[0]; kh < end[0]; ++kh) {
        const int qcol = kh << 7;
        const int kcol = k_off + qcol;
        const int vh0  = kh * REP;

        // 1. Q channel: FP8-rescale + Conv1d + exact SiLU -> keep BF16 in VLM (ZERO qkv_c SRAM write!)
        {
            int5 s0c = {qcol, 0, 0, 0, 0}, s1c = {qcol + 64, 0, 0, 0, 0};
            const float64 ws0 = v_f32_ld_tnsr_b(s0c, w_sint, SW_L0CS);
            const float64 ws1 = v_f32_ld_tnsr_b(s1c, w_sint, SW_L0CS);
            int5 wc = {qcol, 0, 0, 0, 0};
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            for (int k = 0; k < 3; ++k) { int5 sc = {qcol, k, 0, 0, 0}; cp16_cbuf[k] = v_bf16_ld_tnsr_b(sc, conv_in); }
            #pragma loop_unroll(1)
            for (int t = 0; t < T; ++t) {
                int5 tc = {qcol, t, 0, 0, 0};
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, qkvz_raw, SW_L0CS));
                const float64 xs = (float64)cp16_xsc[t];
                const float64_pair_t sf = {rf.v1 * (ws0 * xs), rf.v2 * (ws1 * xs)};
                const bfloat128 cur = v_convert_f32_to_bf16_all_b(sf);
                cp16_cbuf[3 + t] = cur;
                v_bf16_st_tnsr(tc, conv_raw, cur);
                const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a3[t]]);
                const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a2[t]]);
                const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a1[t]]);
                const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur);
                float64 a0 = u0.v1 * w0.v1, a1 = u0.v2 * w0.v2;
                a0 = v_f32_mac_b(u1.v1, w1.v1, a0); a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
                a0 = v_f32_mac_b(u2.v1, w2.v1, a0); a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
                a0 = v_f32_mac_b(u3.v1, w3.v1, a0); a1 = v_f32_mac_b(u3.v2, w3.v2, a1);
                float64_pair_t y;
                CP16_SILU2(a0, a1, y.v1, y.v2);
                cp16_qc_b[t] = v_convert_f32_to_bf16_all_b(y);
            }
        }

        // 2. K channel: FP8-rescale + Conv1d + exact SiLU + immediate Q/K L2 norm + kq_out store!
        {
            int5 s0c = {kcol, 0, 0, 0, 0}, s1c = {kcol + 64, 0, 0, 0, 0};
            const float64 ws0 = v_f32_ld_tnsr_b(s0c, w_sint, SW_L0CS);
            const float64 ws1 = v_f32_ld_tnsr_b(s1c, w_sint, SW_L0CS);
            int5 wc = {kcol, 0, 0, 0, 0};
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 1; const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 2; const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            wc[1] = 3; const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w));
            for (int k = 0; k < 3; ++k) { int5 sc = {kcol, k, 0, 0, 0}; cp16_cbuf[k] = v_bf16_ld_tnsr_b(sc, conv_in); }
            #pragma loop_unroll(1)
            for (int t = 0; t < T; ++t) {
                int5 tc = {kcol, t, 0, 0, 0};
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(tc, qkvz_raw, SW_L0CS));
                const float64 xs = (float64)cp16_xsc[t];
                const float64_pair_t sf = {rf.v1 * (ws0 * xs), rf.v2 * (ws1 * xs)};
                const bfloat128 cur = v_convert_f32_to_bf16_all_b(sf);
                cp16_cbuf[3 + t] = cur;
                v_bf16_st_tnsr(tc, conv_raw, cur);
                const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a3[t]]);
                const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a2[t]]);
                const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(cp16_cbuf[cp16_a1[t]]);
                const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(cur);
                float64 a0 = u0.v1 * w0.v1, a1 = u0.v2 * w0.v2;
                a0 = v_f32_mac_b(u1.v1, w1.v1, a0); a1 = v_f32_mac_b(u1.v2, w1.v2, a1);
                a0 = v_f32_mac_b(u2.v1, w2.v1, a0); a1 = v_f32_mac_b(u2.v2, w2.v2, a1);
                a0 = v_f32_mac_b(u3.v1, w3.v1, a0); a1 = v_f32_mac_b(u3.v2, w3.v2, a1);
                float64_pair_t y;
                CP16_SILU2(a0, a1, y.v1, y.v2);
                const bfloat128 kc_b = v_convert_f32_to_bf16_all_b(y);

                const float64_pair_t qf = cp16_bf16_to_f32_linear(cp16_qc_b[t]);
                const float64_pair_t kf = cp16_bf16_to_f32_linear(kc_b);
                const float64_pair_t ss2 = cp16_row_sum2(
                    v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2),
                    v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2), c4, c2, c1);
                const float64 qn = positive_rsqrt(ss2.v1 + 1.0e-6f) * q_scale;
                const float64 kn = positive_rsqrt(ss2.v2 + 1.0e-6f);
                const float64 ql = qf.v1 * qn, qh = qf.v2 * qn;
                const float64 kl = kf.v1 * kn, khv = kf.v2 * kn;
                cp16_qlo[t] = ql; cp16_qhi[t] = qh;
                cp16_klo[t] = kl; cp16_khi[t] = khv;
                for (int r = 0; r < REP; ++r) {
                    int5 kc = {0, t, vh0 + r, 0, 0};
                    v_f32_st_tnsr(kc, kq_out, kl);  kc[0] = 64; v_f32_st_tnsr(kc, kq_out, khv);
                    int5 qc = {0, T + t, vh0 + r, 0, 0};
                    v_f32_st_tnsr(qc, kq_out, ql);  qc[0] = 64; v_f32_st_tnsr(qc, kq_out, qh);
                }
            }
        }

        // 3. K.Q and K.K dot matrices
        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            float64 rg = 0.0f, ra = 0.0f;
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                const int rbase = r << 4;
                const float64 qtl = cp16_qlo[t], qth = cp16_qhi[t];
                const float64 ktl = cp16_klo[t], kth = cp16_khi[t];
                {
                    const float64 aq0 = row_sum(v_f32_mac_b(kth, qth, ktl * qtl));
                    ra = v_f32_sel_eq_i32_b(ilanes, rbase + t, aq0, ra);
                }
                #pragma loop_unroll(1)
                for (int j = par[t]; j >= 0; j = par[j]) {
                    const float64 kjl = cp16_klo[j], kjh = cp16_khi[j];
                    const float64_pair_t ds = cp16_row_sum2(
                        v_f32_mac_b(kjh, qth, kjl * qtl),
                        v_f32_mac_b(kjh, kth, kjl * ktl), c4, c2, c1);
                    ra = v_f32_sel_eq_i32_b(ilanes, rbase + j, ds.v1, ra);
                    rg = v_f32_sel_eq_i32_b(ilanes, rbase + j, ds.v2, rg);
                }
            }
            cp16_raw_g[tb] = rg;
            cp16_raw_a[tb] = ra;
        }

        // 4. Beta / decay + 2-way interleaved REP==2 log-space meta!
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
        const float64 ldecv = nav * cp16_softplus_v(av);
        const float64 decv  = ink_exp(ldecv);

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
            const float64 L0 = ((pt >= 0) ? cp16_L0[pt] : (float64)0.0f) + ld0;
            const float64 L1 = ((pt >= 0) ? cp16_L1[pt] : (float64)0.0f) + ld1;
            cp16_L0[t] = L0; cp16_L1[t] = L1;
            Lv0 = v_f32_sel_eq_i32_b(ilanes & 15, t, L0, Lv0);
            Lv1 = v_f32_sel_eq_i32_b(ilanes & 15, t, L1, Lv1);
        }
        float64 Dv0, Dv1;
        CP16_EXP2(Lv0, Lv1, Dv0, Dv1);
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
            float64 Lr0 = cp16_L0[t0], Lr1 = cp16_L1[t0];
            if (t0 + 1 < T) {
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 1, cp16_L0[t0 + 1], Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 1, cp16_L1[t0 + 1], Lr1);
            }
            if (t0 + 2 < T) {
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 2, cp16_L0[t0 + 2], Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 2, cp16_L1[t0 + 2], Lr1);
            }
            if (t0 + 3 < T) {
                Lr0 = v_f32_sel_eq_i32_b(ilanes >> 4, 3, cp16_L0[t0 + 3], Lr0);
                Lr1 = v_f32_sel_eq_i32_b(ilanes >> 4, 3, cp16_L1[t0 + 3], Lr1);
            }
            float64 gv0, gv1;
            CP16_EXP2(v_f32_min_b(Lr0 - Lv0, (float64)0.0f), v_f32_min_b(Lr1 - Lv1, (float64)0.0f), gv0, gv1);
            const float64 rg = cp16_raw_g[tb], ra = cp16_raw_a[tb];
            int5 mca = {64 + (tb << 6), vh0, 0, 0, 0}, mcb = {64 + (tb << 6), vh0 + 1, 0, 0, 0};
            v_f32_st_tnsr(mca, meta, rg * gv0); v_f32_st_tnsr(mcb, meta, rg * gv1);
            mca[0] = 320 + (tb << 6); mcb[0] = 320 + (tb << 6);
            v_f32_st_tnsr(mca, meta, ra * gv0); v_f32_st_tnsr(mcb, meta, ra * gv1);
        }
    }
}
