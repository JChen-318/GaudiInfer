// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Fused FP8-Rescale(z) + Chunkwise-16 GDN Triangular Solve + Gated RMSNorm!
// Pairs with q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2 to eliminate ALL 36 q4e_fp8_rescale_bf16 launches on gdn_qkvz!
// Tensors (dim 0 fastest):
//   pr       f32  [128, 32, 48]
//   qkv_c    bf16 [10240, 16]
//   qkvz_raw bf16 [16384, 16]
//   x_sc     f32  [64, 16]
//   w_sint   f32  [16384]
//   meta     f32  [576, 48]
//   norm_w   bf16 [128]
//   par_buf  i32  [16]
//   u_out    f32  [128, 16, 48]
//   out      bf16 [6144, 16]
// Index space: [48] (2 heads/TPC across 24 TPCs). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64_pair_t cs16f_bf16_to_f32_linear(bfloat128 input) {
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

#define CS16F_F32_2_TO_BF16(Q0, Q1, B0) do { \
    const bfloat128 sp0_ = v_convert_f32_to_bf16_b((Q0), 0, SW_RHNE, (bfloat128)0); \
    const bfloat128 sp1_ = v_convert_f32_to_bf16_b((Q1), 0, SW_RHNE, (bfloat128)0); \
    bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
    pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_); \
    pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_); \
    bfloat128 lo0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0); \
    const bfloat128 lo1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0); \
    lo0_ = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 0, 2, MkWr(1, 1), lo0_); \
    (B0) = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 1, 3, MkWr(1, 1), lo0_); \
} while (0)

static inline float64 cs16f_bcast_lane16(float64 dg_vec, int lane) {
    const int grp = (lane >> 3) & 1;
    const int l8  = lane & 7;
    const float64 sw = v_f32_mov_group_b(dg_vec, 0xffffffff, 63, 0);
    const float64 g_rep = (grp == 0)
        ? v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
              SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, dg_vec)
        : v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
              SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, dg_vec);
    return v_f32_shuffle_b(g_rep, (uchar256)(unsigned char)(0x80 | l8), 0, g_rep);
}

static inline float64 cs16f_dg_rep(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

__local__ float64 cs16fv_ul[16], cs16fv_uh[16];
__local__ float64 cs16fv_meta[9];
__local__ float   cs16fv_xsc[16];

void main(tensor pr, tensor qkv_c, tensor qkvz_raw, tensor x_sc, tensor w_sint,
          tensor meta, tensor norm_w, tensor par_buf, tensor u_out, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkv_c, 1);
    const int ntb = (T + 3) >> 2;
    const int v_off = 4096, z_off = get_dim_size(qkv_c, 0);

    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
        int5 xc = {0, t, 0, 0, 0};
        cs16fv_xsc[t] = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
    }

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);

    for (int vh = start[0]; vh < end[0]; ++vh) {
        const int vbase = v_off + (vh << 7);
        const int zbase = z_off + (vh << 7);
        int5 zs0c = {zbase, 0, 0, 0, 0}, zs1c = {zbase + 64, 0, 0, 0, 0};
        const float64 zs0 = v_f32_ld_tnsr_b(zs0c, w_sint, SW_L0CS);
        const float64 zs1 = v_f32_ld_tnsr_b(zs1c, w_sint, SW_L0CS);

        {
            int5 mc0 = {0, vh, 0, 0, 0};
            cs16fv_meta[0] = v_f32_ld_tnsr_b(mc0, meta, SW_L0CS);
            for (int k = 0; k < ntb; ++k) {
                int5 mgc = {(1 + k) << 6, vh, 0, 0, 0};
                int5 mac = {(5 + k) << 6, vh, 0, 0, 0};
                cs16fv_meta[1 + k] = v_f32_ld_tnsr_b(mgc, meta, SW_L0CS);
                cs16fv_meta[5 + k] = v_f32_ld_tnsr_b(mac, meta, SW_L0CS);
            }
        }
        const float64 m0      = cs16fv_meta[0];
        const float64 beta_dg = cs16f_dg_rep(m0, 1);
        const float64 D_dg    = cs16f_dg_rep(m0, 2);

        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 mg = cs16fv_meta[1 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 vc = {vbase, t, 0, 0, 0};
                const float64_pair_t vf = cs16f_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc, qkv_c));
                int5 pc = {0, t, vh, 0, 0};
                const float64 pl = v_f32_ld_tnsr_b(pc, pr);
                pc[0] = 64;
                const float64 ph = v_f32_ld_tnsr_b(pc, pr);
                const float64 Dt = cs16f_bcast_lane16(D_dg, t);
                float64 al = vf.v1 - pl * Dt;
                float64 ah = vf.v2 - ph * Dt;
                const int pt = par[t];
                if (pt >= 0) {
                    const float64 row_g    = cs16f_dg_rep(mg, r);
                    const float64 row_g_sw = v_f32_mov_group_b(row_g, 0xffffffff, 63, 0);
                    const float64 g_lo = v_f32_mov_dual_group_all_b(row_g_sw, 0xffffffff, 0, 1, 2, 3,
                        SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, row_g);
                    const float64 g_hi = v_f32_mov_dual_group_all_b(row_g_sw, 0xffffffff, 0, 1, 2, 3,
                        SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, row_g);
                    #pragma loop_unroll(1)
                    for (int j = pt; j >= 0; j = par[j]) {
                        const float64 src = (j < 8) ? g_lo : g_hi;
                        const float64 g = -v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                        al = v_f32_mac_b(g, cs16fv_ul[j], al);
                        ah = v_f32_mac_b(g, cs16fv_uh[j], ah);
                    }
                }
                const float64 bt = cs16f_bcast_lane16(beta_dg, t);
                al = al * bt;
                ah = ah * bt;
                cs16fv_ul[t] = al;
                cs16fv_uh[t] = ah;
                int5 uc = {0, t, vh, 0, 0};
                v_f32_st_tnsr(uc, u_out, al);
                uc[0] = 64;
                v_f32_st_tnsr(uc, u_out, ah);
            }
        }

        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 ma = cs16fv_meta[5 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 rc = {0, T + t, vh, 0, 0};
                const float64 rl = v_f32_ld_tnsr_b(rc, pr);
                rc[0] = 64;
                const float64 rh = v_f32_ld_tnsr_b(rc, pr);
                const float64 Dt = cs16f_bcast_lane16(D_dg, t);
                float64 ol = rl * Dt;
                float64 oh = rh * Dt;
                const float64 row_a    = cs16f_dg_rep(ma, r);
                const float64 row_a_sw = v_f32_mov_group_b(row_a, 0xffffffff, 63, 0);
                const float64 a_lo = v_f32_mov_dual_group_all_b(row_a_sw, 0xffffffff, 0, 1, 2, 3,
                    SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, row_a);
                const float64 a_hi = v_f32_mov_dual_group_all_b(row_a_sw, 0xffffffff, 0, 1, 2, 3,
                    SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, row_a);
                #pragma loop_unroll(1)
                for (int j = t; j >= 0; j = par[j]) {
                    const float64 src = (j < 8) ? a_lo : a_hi;
                    const float64 a = v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                    ol = v_f32_mac_b(a, cs16fv_ul[j], ol);
                    oh = v_f32_mac_b(a, cs16fv_uh[j], oh);
                }

                bfloat128 xb;
                CS16F_F32_2_TO_BF16(ol, oh, xb);
                const float128 xf = v_convert_bf16_to_f32_all_b(xb);
                int5 zc = {zbase, t, 0, 0, 0};
                const float128 zrf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz_raw, SW_L0CS));
                const float64 xs = (float64)cs16fv_xsc[t];
                const float64_pair_t zsf = {zrf.v1 * (zs0 * xs), zrf.v2 * (zs1 * xs)};
                const float128 zf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(zsf));

                const float64 ss = row_sum(v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2));
                const float64 inv = positive_rsqrt(ss * (1.0f / 128.0f) + eps);
                float64_pair_t nf = {xf.v1 * inv, xf.v2 * inv};
                const bfloat128 nb = wb * v_convert_f32_to_bf16_all_b(nf);
                const float128 nbf = v_convert_bf16_to_f32_all_b(nb);

                // 2-way interleaved EXACT degree-5 + 3-Newton F32 sigmoid (bit-identical to ink_sigmoid!)
                const float64 _c0 = v_f32_max_b(-v_f32_abs_b(zf.v1), -87.0f), _c1 = v_f32_max_b(-v_f32_abs_b(zf.v2), -87.0f);
                const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f;
                const int64   _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);
                const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);
                float64 _p0 = v_f32_mac_b(0.0013333558f, _f0, 0.0096181291f), _p1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f);
                _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f);
                _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f);
                _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f);
                _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f);
                const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23), _e1 = _p1 * as_float64((_n1 + 127) << 23);
                const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1;
                float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)), _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));
                _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
                _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
                _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1);
                float64_pair_t out_f = {
                    nbf.v1 * v_f32_sel_less_f32_b(zf.v1, 0.0f, _e0 * _r0, _r0),
                    nbf.v2 * v_f32_sel_less_f32_b(zf.v2, 0.0f, _e1 * _r1, _r1),
                };
                int5 oc = {vh << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(out_f));
            }
        }
    }
}
