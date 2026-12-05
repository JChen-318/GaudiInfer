// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=8 Chunkwise-8 GDN Triangular Solve + Gated RMSNorm (Vectorized meta load: 3 vector loads, ZERO s_f32_ld_g!).
// Takes MME FP32 output pr [128, 16, 48] (rows 0..7 = S_0 @ K, rows 8..15 = S_0 @ Q), solves u[0..7] via 28 vector FMAs
// (saved to u_out for lazy rank-acc commit!), computes o[0..7] via 36 vector FMAs, and applies gated 1-centered RMSNorm * sigmoid(z).
// Tensors (dim 0 fastest):
//   pr      f32  [128, 16, 48]
//   qkv_c   bf16 [10240, 8]
//   qkvz    bf16 [16384, 8]
//   meta    f32  [192, 48]
//   norm_w  bf16 [128]
//   u_out   f32  [128, 8, 48]
//   out     bf16 [6144, 8]
// Index space: [48] (2 heads/TPC across 24 TPCs). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64_pair_t cs_bf16_to_f32_linear(bfloat128 input) {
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

#define CS_F32_2_TO_BF16(Q0, Q1, B0) do { \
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

static inline float64 cs8_dg_rep(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline float64 cs8_grp_rep(float64 dg_vec, int grp) {
    const float64 sw = v_f32_mov_group_b(dg_vec, 0xffffffff, 63, 0);
    return (grp == 0)
        ? v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
              SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, dg_vec)
        : v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
              SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, dg_vec);
}

__local__ float64 cs_ul[8], cs_uh[8];

void main(tensor pr, tensor qkv_c, tensor qkvz, tensor meta, tensor norm_w, tensor u_out, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int v_off = 4096;
    const int z_off = get_dim_size(qkv_c, 0);  // 8192 (HV=32) or 10240 (HV=48)

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);

    for (int vh = start[0]; vh < end[0]; ++vh) {
        const int vbase = v_off + (vh << 7);

        // Load ALL 192 floats of meta in 3 vector loads (ZERO blocking s_f32_ld_g!)
        int5 mc0 = {0, vh, 0, 0, 0}, mc1 = {64, vh, 0, 0, 0}, mc2 = {128, vh, 0, 0, 0};
        const float64 m0 = v_f32_ld_tnsr_b(mc0, meta, SW_L0CS);
        const float64 m1 = v_f32_ld_tnsr_b(mc1, meta, SW_L0CS);
        const float64 m2 = v_f32_ld_tnsr_b(mc2, meta, SW_L0CS);
        const float64 beta_all = cs8_grp_rep(cs8_dg_rep(m0, 0), 1);  // meta[8..15]
        const float64 D_all    = cs8_grp_rep(cs8_dg_rep(m0, 1), 0);  // meta[16..23]

        // 1. Triangular solve for u[0..7]
        #pragma loop_unroll(1)
        for (int dg = 0; dg < 4; ++dg) {
            const float64 g_dg = cs8_dg_rep(m1, dg);
            #pragma loop_unroll(1)
            for (int r = 0; r < 2; ++r) {
                const int t = (dg << 1) + r;
                int5 vc = {vbase, t, 0, 0, 0};
                const float64_pair_t vf = cs_bf16_to_f32_linear(v_bf16_ld_tnsr_b(vc, qkv_c));
                int5 pc = {0, t, vh, 0, 0};
                const float64 pl = v_f32_ld_tnsr_b(pc, pr);
                pc[0] = 64;
                const float64 ph = v_f32_ld_tnsr_b(pc, pr);
                const float64 Dt = v_f32_shuffle_b(D_all, (uchar256)(unsigned char)(0x80 | t), 0, D_all);
                float64 al = vf.v1 - pl * Dt;
                float64 ah = vf.v2 - ph * Dt;
                const float64 g_row = cs8_grp_rep(g_dg, r);
                #pragma loop_unroll(1)
                for (int j = 0; j < t; ++j) {
                    const float64 g = -v_f32_shuffle_b(g_row, (uchar256)(unsigned char)(0x80 | j), 0, g_row);
                    al = v_f32_mac_b(g, cs_ul[j], al);
                    ah = v_f32_mac_b(g, cs_uh[j], ah);
                }
                const float64 bt = v_f32_shuffle_b(beta_all, (uchar256)(unsigned char)(0x80 | t), 0, beta_all);
                al = al * bt;
                ah = ah * bt;
                cs_ul[t] = al;
                cs_uh[t] = ah;
                int5 uc = {0, t, vh, 0, 0};
                v_f32_st_tnsr(uc, u_out, al);
                uc[0] = 64;
                v_f32_st_tnsr(uc, u_out, ah);
            }
        }

        // 2. Output o[0..7] + gated 1-centered RMSNorm * sigmoid(z)
        #pragma loop_unroll(1)
        for (int dg = 0; dg < 4; ++dg) {
            const float64 a_dg = cs8_dg_rep(m2, dg);
            #pragma loop_unroll(1)
            for (int r = 0; r < 2; ++r) {
                const int t = (dg << 1) + r;
                int5 rc = {0, 8 + t, vh, 0, 0};
                const float64 rl = v_f32_ld_tnsr_b(rc, pr);
                rc[0] = 64;
                const float64 rh = v_f32_ld_tnsr_b(rc, pr);
                const float64 Dt = v_f32_shuffle_b(D_all, (uchar256)(unsigned char)(0x80 | t), 0, D_all);
                float64 ol = rl * Dt;
                float64 oh = rh * Dt;
                const float64 a_row = cs8_grp_rep(a_dg, r);
                #pragma loop_unroll(1)
                for (int j = 0; j <= t; ++j) {
                    const float64 a = v_f32_shuffle_b(a_row, (uchar256)(unsigned char)(0x80 | j), 0, a_row);
                    ol = v_f32_mac_b(a, cs_ul[j], ol);
                    oh = v_f32_mac_b(a, cs_uh[j], oh);
                }

                bfloat128 xb;
                CS_F32_2_TO_BF16(ol, oh, xb);
                const float128 xf = v_convert_bf16_to_f32_all_b(xb);
                int5 zc = {z_off + (vh << 7), t, 0, 0, 0};
                const float128 zf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));

                const float64 ss = row_sum(v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2));
                const float64 inv = positive_rsqrt(ss * (1.0f / 128.0f) + eps);
                float64_pair_t nf = {xf.v1 * inv, xf.v2 * inv};
                const bfloat128 nb = wb * v_convert_f32_to_bf16_all_b(nf);
                const float128 nbf = v_convert_bf16_to_f32_all_b(nb);

                float64_pair_t out_f = {nbf.v1 * ink_sigmoid(zf.v1), nbf.v2 * ink_sigmoid(zf.v2)};
                int5 oc = {vh << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(out_f));
            }
        }
    }
}
