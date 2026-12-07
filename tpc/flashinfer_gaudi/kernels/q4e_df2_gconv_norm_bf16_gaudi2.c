// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp/Qwen4Moe DFlash2 Fused Stage-1 Dynamic 2-Tap Grouped Conv + Residual Add + Next 1-Centered RMSNorm!
// Eliminates 10 separate q4e_df2_norm_bf16 launches + 10 SOB handoffs per 5-layer DFlash2 draft pass!
// Also replaces scalar broadcast_8_groups (128 s_bf16_ld_g/token) with 1 vector load + 3-op VPU shuffle!
// Exact bit-for-bit match to q4e_df2_gconv_bf16(mode=1) + q4e_df2_norm_bf16!
// Tensors (dim 0 fastest):
//   0: x       bf16 [H, B]       (H = 2048 or 2560)
//   1: coeff   bf16 [4*NG, B]    (NG = H / 16 = 128 or 160; stage-1 taps at 2*NG and 3*NG)
//   2: base    bf16 [H, 2, 2]    (stage=1 -> [col, tap, 1])
//   3: res     bf16 [H, B]       (h0 or h1)
//   4: norm_w  bf16 [H]          (post_norm, next in_norm, or final norm)
//   5: out     bf16 [H, B]       (residual output h1 or h0)
//   6: xn_out  bf16 [H, B]       (normalized output s_.xn)
// Index space: [B] (1 token per TPC: B=8 or B=16). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define DF2GN_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ bfloat128 df2gn_xv[20];
__local__ uchar256  df2gn_sh[4];

static inline float64 df2gn_bcast_dg(float64 v, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, DF2GN_ALL_DG, v);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, DF2GN_ALL_DG, v);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, DF2GN_ALL_DG, v);
    else              return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, DF2GN_ALL_DG, v);
}

void main(tensor x, tensor coeff, tensor base, tensor res, tensor norm_w, tensor out, tensor xn_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x, 0);
    const int nvec   = H >> 7;   // 16 (H=2048) or 20 (H=2560)
    const int NG     = H >> 4;   // 128 or 160
    const float inv_h = ink_srecip((float)H);

    // Precompute 4 intra-DG shuffle masks: lane l (DG k = l>>4) reads lane (4*sub + k) of its DG
    const uint64 lid   = read_lane_id_4b_b();
    const uint64 dg_id = lid >> 4;
    const uint64 gbit  = (lid >> 3) & 1u;
    #pragma loop_unroll(4)
    for (int sub = 0; sub < 4; ++sub) {
        const uint64 idx = (unsigned)(sub << 2) + dg_id;
        const uint64 su = ((idx & 7u) | ((idx & 8u) << 2) | 0x80u) * 0x01010101u;
        df2gn_sh[sub] = *((uchar256*)&su);
    }

    #pragma loop_unroll(1)
    for (int b = start[0]; b < end[0]; ++b) {
        // Vector-load ALL stage-1 tap-0 (and tap-1 if b>0) coefficients in 1-2 vector loads!
        int5 c0a = {NG << 1, b, 0, 0, 0};
        const float64_pair_t d0_lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0a, coeff, SW_L0CS));
        float64_pair_t d0_hi = {(float64)0.0f, (float64)0.0f};
        if (NG > 128) {
            int5 c0b = {(NG << 1) + 128, b, 0, 0, 0};
            d0_hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0b, coeff, SW_L0CS));
        }

        float64_pair_t d1_lo = {(float64)0.0f, (float64)0.0f};
        float64_pair_t d1_hi = {(float64)0.0f, (float64)0.0f};
        if (b > 0) {
            int5 c1a = {3 * NG, b, 0, 0, 0};
            d1_lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1a, coeff, SW_L0CS));
            if (NG > 128) {
                int5 c1b = {3 * NG + 128, b, 0, 0, 0};
                d1_hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1b, coeff, SW_L0CS));
            }
        }

        float128 s0 = {0}, s1 = {0};
        #pragma loop_unroll(1)
        for (int cg = 0; cg < nvec; ++cg) {
            const int col = cg << 7;
            const int dg  = (cg >> 2) & 3;
            const int sub = cg & 3;
            const uchar256 sh = df2gn_sh[sub];

            const float64 ev0_s = (cg < 16) ? d0_lo.v1 : d0_hi.v1;
            const float64 od0_s = (cg < 16) ? d0_lo.v2 : d0_hi.v2;
            const float64 ev0_d = df2gn_bcast_dg(ev0_s, dg);
            const float64 od0_d = df2gn_bcast_dg(od0_s, dg);
            const float64 d0 = v_f32_sel_eq_u32_b(gbit, 0u,
                                                  v_f32_shuffle_b(ev0_d, sh, 0, ev0_d),
                                                  v_f32_shuffle_b(od0_d, sh, 0, od0_d));

            int5 bc0 = {col, 0, 1, 0, 0};
            int5 xc  = {col, b, 0, 0, 0};
            const float64_pair_t bk0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc0, base, SW_L0CS));
            const float64_pair_t cur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x, SW_L0CS));

            float64_pair_t y = {(bk0.v1 + d0) * cur.v1, (bk0.v2 + d0) * cur.v2};
            if (b > 0) {
                const float64 ev1_s = (cg < 16) ? d1_lo.v1 : d1_hi.v1;
                const float64 od1_s = (cg < 16) ? d1_lo.v2 : d1_hi.v2;
                const float64 ev1_d = df2gn_bcast_dg(ev1_s, dg);
                const float64 od1_d = df2gn_bcast_dg(od1_s, dg);
                const float64 d1 = v_f32_sel_eq_u32_b(gbit, 0u,
                                                      v_f32_shuffle_b(ev1_d, sh, 0, ev1_d),
                                                      v_f32_shuffle_b(od1_d, sh, 0, od1_d));
                int5 bc1 = {col, 1, 1, 0, 0};
                int5 xp  = {col, b - 1, 0, 0, 0};
                const float64_pair_t bk1  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc1, base, SW_L0CS));
                const float64_pair_t prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xp, x, SW_L0CS));
                y.v1 = v_f32_mac_b(bk1.v1 + d1, prev.v1, y.v1);
                y.v2 = v_f32_mac_b(bk1.v2 + d1, prev.v2, y.v2);
            }

            // Round conv output to BF16 before residual add to match PyTorch & q4e_df2_gconv_bf16
            const float64_pair_t yb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, res, SW_L0CS));
            const float64_pair_t of = {rf.v1 + yb.v1, rf.v2 + yb.v2};
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(of);
            v_bf16_st_tnsr(xc, out, ob);
            df2gn_xv[cg] = ob;
            if ((cg & 1) == 0) s0 = v_bf16_mac_acc32_b(ob, ob, s0, 0);
            else               s1 = v_bf16_mac_acc32_b(ob, ob, s1, 0);
        }

        const float64 r = positive_rsqrt(row_sum((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) * inv_h + eps);
        #pragma loop_unroll(1)
        for (int i = 0; i < nvec; ++i) {
            const int col = i << 7;
            int5 wc = {col, 0, 0, 0, 0};
            const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(df2gn_xv[i]);
            const float64_pair_t nrm = {xf.v1 * r, xf.v2 * r};
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(nrm);
            int5 oc = {col, b, 0, 0, 0};
            v_bf16_st_tnsr(oc, xn_out, v_bf16_mul_b(nb, wb));
        }
    }
}
