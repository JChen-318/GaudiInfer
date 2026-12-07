// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused HC Up FP8-Rescale (natural BF16 scales!) + HC Input Mix + Per-Row FP8 Quant (COMPACT <=11 KiB .text!).
// Single unified SWP loop: skips 16 KiB w_up VLM preload when ntok==1 (100% of T=1, V=4/6/8/16!), caches in VLM for Prefill!
// Tensors (dim 0 fastest):
//   hn        bf16 [4*H, T]
//   u_raw     bf16 [4*H, T]
//   d1_sc     f32  [64, T]     (may alias xq_sc; read before overwrite!)
//   w_up_bf16 bf16 [4*H]       (natural BF16 per-channel FP8 weight scales)
//   mixed     bf16 [H, T]
//   xq_f8     f8   [H, T]
//   xq_sc     f32  [64, T]
// Index space: [T]. Params: write_bf16 (i32: 0 or 1).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 hmqf_v[20];    // 5 KiB VLM
__local__ bfloat128 hmqf_wup[80];  // 20 KiB VLM (used only for multi-token Prefill!)
__local__ uchar256  hmqf_sh[3];    // 0.75 KiB VLM

#define HMQF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 hmqf_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, HMQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, HMQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define HMQF_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                            \
        const minifloat256 sp0_ = v_convert_bf16_to_f8_b((A0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp1_ = v_convert_bf16_to_f8_b((B0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp2_ = v_convert_bf16_to_f8_b((A1), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp3_ = v_convert_bf16_to_f8_b((B1), 0, SW_CLIP_FP, (minifloat256)0);    \
        minifloat256 p0_ = v_f8_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p1_ = v_f8_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p2_ = v_f8_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p3_ = v_f8_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        p0_ = v_f8_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                    \
        p1_ = v_f8_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                    \
        p2_ = v_f8_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                    \
        p3_ = v_f8_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                    \
        p0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, (minifloat256)0);                         \
        p1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, (minifloat256)0);                         \
        p2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, (minifloat256)0);                         \
        p3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, (minifloat256)0);                         \
        p0_ = v_f8_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                       \
        p2_ = v_f8_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                       \
        (OUT0) = v_f8_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                    \
        (OUT1) = v_f8_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                    \
    } while (0)

void main(tensor hn, tensor u_raw, tensor d1_sc, tensor w_up_bf16,
          tensor mixed, tensor xq_f8, tensor xq_sc, int write_bf16)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(mixed, 0);
    const int H2     = H << 1, H3 = H + H2, NC = H >> 7, NP = NC >> 1;
    const int wbf    = write_bf16;
    const int multi  = (end[0] - start[0]) > 1;

    if (multi) {
        #pragma loop_unroll(1)
        for (int cg = 0; cg < NC; ++cg) {
            const int col = cg << 7;
            int5 w0 = {col, 0, 0, 0, 0}, w1 = {H + col, 0, 0, 0, 0};
            int5 w2 = {H2 + col, 0, 0, 0, 0}, w3 = {H3 + col, 0, 0, 0, 0};
            hmqf_wup[(cg << 2) + 0] = v_bf16_ld_tnsr_b(w0, w_up_bf16);
            hmqf_wup[(cg << 2) + 1] = v_bf16_ld_tnsr_b(w1, w_up_bf16);
            hmqf_wup[(cg << 2) + 2] = v_bf16_ld_tnsr_b(w2, w_up_bf16);
            hmqf_wup[(cg << 2) + 3] = v_bf16_ld_tnsr_b(w3, w_up_bf16);
        }
    }

    bfloat128 tab0, tab1;
    bf16_sig_lut_qtr_init(&tab0, &tab1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    hmqf_sh[0] = *((uchar256*)&c4u);
    hmqf_sh[1] = *((uchar256*)&c2u);
    hmqf_sh[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 dsc_c = {0, t, 0, 0, 0};
        const float64 dsc_f = v_f32_ld_tnsr_b(dsc_c, d1_sc, SW_L0CS);
        const float64_pair_t dsc_p = {dsc_f, dsc_f};
        const bfloat128 dsc_b = v_convert_f32_to_bf16_all_b(dsc_p);

        int5 uc0 = {0, t, 0, 0, 0}, uc1 = {H, t, 0, 0, 0}, uc2 = {H2, t, 0, 0, 0}, uc3 = {H3, t, 0, 0, 0};
        bfloat128 ur0 = v_bf16_ld_tnsr_b(uc0, u_raw, SW_L0CS), ur1 = v_bf16_ld_tnsr_b(uc1, u_raw, SW_L0CS);
        bfloat128 ur2 = v_bf16_ld_tnsr_b(uc2, u_raw, SW_L0CS), ur3 = v_bf16_ld_tnsr_b(uc3, u_raw, SW_L0CS);
        bfloat128 mx = (bfloat128)0;

        #pragma loop_unroll(1)
        for (int cg = 0; cg < NC; ++cg) {
            const int col = cg << 7;
            bfloat128 wu0, wu1, wu2, wu3;
            if (multi) {
                const int wb = cg << 2;
                wu0 = hmqf_wup[wb + 0]; wu1 = hmqf_wup[wb + 1];
                wu2 = hmqf_wup[wb + 2]; wu3 = hmqf_wup[wb + 3];
            } else {
                int5 wc0 = {col, 0, 0, 0, 0}, wc1 = {H + col, 0, 0, 0, 0};
                int5 wc2 = {H2 + col, 0, 0, 0, 0}, wc3 = {H3 + col, 0, 0, 0, 0};
                wu0 = v_bf16_ld_tnsr_b(wc0, w_up_bf16, SW_L0CS); wu1 = v_bf16_ld_tnsr_b(wc1, w_up_bf16, SW_L0CS);
                wu2 = v_bf16_ld_tnsr_b(wc2, w_up_bf16, SW_L0CS); wu3 = v_bf16_ld_tnsr_b(wc3, w_up_bf16, SW_L0CS);
            }
            int5 hc0 = {col, t, 0, 0, 0}, hc1 = {H + col, t, 0, 0, 0};
            int5 hc2 = {H2 + col, t, 0, 0, 0}, hc3 = {H3 + col, t, 0, 0, 0};
            const bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, hn, SW_L0CS), h1 = v_bf16_ld_tnsr_b(hc1, hn, SW_L0CS);
            const bfloat128 h2 = v_bf16_ld_tnsr_b(hc2, hn, SW_L0CS), h3 = v_bf16_ld_tnsr_b(hc3, hn, SW_L0CS);

            const bfloat128 u0 = ur0 * (wu0 * dsc_b), u1 = ur1 * (wu1 * dsc_b);
            const bfloat128 u2 = ur2 * (wu2 * dsc_b), u3 = ur3 * (wu3 * dsc_b);
            if (cg + 1 < NC) {
                const int ncol = (cg + 1) << 7;
                uc0[0] = ncol; uc1[0] = H + ncol; uc2[0] = H2 + ncol; uc3[0] = H3 + ncol;
                ur0 = v_bf16_ld_tnsr_b(uc0, u_raw, SW_L0CS); ur1 = v_bf16_ld_tnsr_b(uc1, u_raw, SW_L0CS);
                ur2 = v_bf16_ld_tnsr_b(uc2, u_raw, SW_L0CS); ur3 = v_bf16_ld_tnsr_b(uc3, u_raw, SW_L0CS);
            }
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT_QTR(u0, u1, u2, u3, tab0, tab1, s0, s1, s2, s3);
            float128 pa0 = {0}, pa1 = {0};
            pa0 = v_bf16_mac_acc32_b(s0, h0, pa0, 0);
            pa1 = v_bf16_mac_acc32_b(s1, h1, pa1, 0);
            pa0 = v_bf16_mac_acc32_b(s2, h2, pa0, 0);
            pa1 = v_bf16_mac_acc32_b(s3, h3, pa1, 0);
            float64_pair_t pf = {pa0.v1 + pa1.v1, pa0.v2 + pa1.v2};
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(pf);
            hmqf_v[cg] = xb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(xb));
            if (wbf) v_bf16_st_tnsr(hc0, mixed, xb);
        }

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx);
        const float64 ma64 = hmqf_max64(v_f32_max_b(mfa.v1, mfa.v2), hmqf_sh[0], hmqf_sh[1], hmqf_sh[2]);
        const float64 sca = (ma64 + 1e-8f) * (1.0f / 240.0f);
        float64 ia = as_float64((int64)0x7ef311c3 - as_int64(sca));
        ia = ia * (2.0f - sca * ia);
        ia = ia * (2.0f - sca * ia);
        ia = ia * (2.0f - sca * ia);
        const float64_pair_t ipa = {ia, ia};
        const bfloat128 iba = v_convert_f32_to_bf16_all_b(ipa);
        int5 sca_c = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sca_c, xq_sc, sca);

        #pragma loop_unroll(1)
        for (int p = 0; p < NP; p += 2) {
            minifloat256 q0, q1;
            HMQF_PAIR256_2(hmqf_v[p * 2] * iba,       hmqf_v[p * 2 + 1] * iba,
                           hmqf_v[(p + 1) * 2] * iba, hmqf_v[(p + 1) * 2 + 1] * iba, q0, q1);
            int5 qa = {p << 8, t, 0, 0, 0}, qb = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(qa, xq_f8, q0);
            v_f8_st_tnsr(qb, xq_f8, q1);
        }
    }
}
