// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Direct Prefill Fused Shared-Expert SwiGLU (6-op BF16_SIG4_LUT!) + Per-Row FP8 Quant for FP8 p_mlp_shdn!
// Replaces 28-op polynomial SHF_SIG4 + serial s_f32_ld_g + BF16 p_mlp_shdn with 2x faster FP8 MME!
// Tensors (dim 0 fastest):
//   gsh       bf16 [1280, T]    (256 router + 512 gate + 512 up)
//   gsh_sint  f32  [1280]       (interleaved F32 FP8 scales)
//   x_sc      f32  [64, T]
//   sh_act_f8 f8   [512, T]
//   sh_act_sc f32  [64, T]
// Index space: [T/2] (2 tokens/item). Params: none.
#include "bf16_sig_lut_gaudi2.h"

__local__ float64   shq8_gs[8];
__local__ float64   shq8_us[8];
__local__ bfloat128 shq8_a[8];  // 2 tokens x 4 vectors (2 KiB VLM)

#define SHQ8_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define SHQ8_MAX64_2(XA, XB, C4, C2, C1) do {                                                       \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, SHQ8_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, SHQ8_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, SHQ8_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, SHQ8_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                    \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                    \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                             \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                             \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                             \
    } while (0)

#define SHQ8_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                             \
        const minifloat256 sp0_ = v_convert_bf16_to_f8_b((A0), 0, SW_CLIP_FP, (minifloat256)0);     \
        const minifloat256 sp1_ = v_convert_bf16_to_f8_b((B0), 0, SW_CLIP_FP, (minifloat256)0);     \
        const minifloat256 sp2_ = v_convert_bf16_to_f8_b((A1), 0, SW_CLIP_FP, (minifloat256)0);     \
        const minifloat256 sp3_ = v_convert_bf16_to_f8_b((B1), 0, SW_CLIP_FP, (minifloat256)0);     \
        minifloat256 p0_ = v_f8_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);            \
        minifloat256 p1_ = v_f8_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);            \
        minifloat256 p2_ = v_f8_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);            \
        minifloat256 p3_ = v_f8_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);            \
        p0_ = v_f8_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                     \
        p1_ = v_f8_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                     \
        p2_ = v_f8_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                     \
        p3_ = v_f8_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                     \
        p0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, (minifloat256)0);                          \
        p1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, (minifloat256)0);                          \
        p2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, (minifloat256)0);                          \
        p3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, (minifloat256)0);                          \
        p0_ = v_f8_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                        \
        p2_ = v_f8_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                        \
        (OUT0) = v_f8_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                     \
        (OUT1) = v_f8_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                     \
    } while (0)

void main(tensor gsh, tensor gsh_sint, tensor x_sc, tensor sh_act_f8, tensor sh_act_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int E = 256, u0_off = 768;

    for (int i = 0; i < 8; ++i) {
        int5 gc = {E + (i << 6), 0, 0, 0, 0};
        int5 uc = {u0_off + (i << 6), 0, 0, 0, 0};
        shq8_gs[i] = v_f32_ld_tnsr_b(gc, gsh_sint);
        shq8_us[i] = v_f32_ld_tnsr_b(uc, gsh_sint);
    }

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int pr = start[0]; pr < end[0]; ++pr) {
        const int t = pr << 1;
        bfloat128 mx_pair[2];

        #pragma loop_unroll(1)
        for (int sub = 0; sub < 2; ++sub) {
            const int tok = t + sub;
            int5 xc = {0, tok, 0, 0, 0};
            const float64 xsc = v_f32_ld_tnsr_b(xc, x_sc, SW_L0CS);
            int5 g0c={256,tok,0,0,0}, g1c={384,tok,0,0,0}, g2c={512,tok,0,0,0}, g3c={640,tok,0,0,0};
            int5 u0c={768,tok,0,0,0}, u1c={896,tok,0,0,0}, u2c={1024,tok,0,0,0}, u3c={1152,tok,0,0,0};
            const bfloat128 rg0 = v_bf16_ld_tnsr_b(g0c, gsh, SW_L0CS), rg1 = v_bf16_ld_tnsr_b(g1c, gsh, SW_L0CS);
            const bfloat128 rg2 = v_bf16_ld_tnsr_b(g2c, gsh, SW_L0CS), rg3 = v_bf16_ld_tnsr_b(g3c, gsh, SW_L0CS);
            const bfloat128 ru0 = v_bf16_ld_tnsr_b(u0c, gsh, SW_L0CS), ru1 = v_bf16_ld_tnsr_b(u1c, gsh, SW_L0CS);
            const bfloat128 ru2 = v_bf16_ld_tnsr_b(u2c, gsh, SW_L0CS), ru3 = v_bf16_ld_tnsr_b(u3c, gsh, SW_L0CS);

            bfloat128 g0, g1, g2, g3, u0, u1, u2, u3;
            {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(rg0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(rg1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(rg2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(rg3);
                const float64_pair_t p0 = {f0.v1 * (shq8_gs[0] * xsc), f0.v2 * (shq8_gs[1] * xsc)};
                const float64_pair_t p1 = {f1.v1 * (shq8_gs[2] * xsc), f1.v2 * (shq8_gs[3] * xsc)};
                const float64_pair_t p2 = {f2.v1 * (shq8_gs[4] * xsc), f2.v2 * (shq8_gs[5] * xsc)};
                const float64_pair_t p3 = {f3.v1 * (shq8_gs[6] * xsc), f3.v2 * (shq8_gs[7] * xsc)};
                g0 = v_convert_f32_to_bf16_all_b(p0); g1 = v_convert_f32_to_bf16_all_b(p1);
                g2 = v_convert_f32_to_bf16_all_b(p2); g3 = v_convert_f32_to_bf16_all_b(p3);
            }
            {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(ru0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(ru1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(ru2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(ru3);
                const float64_pair_t p0 = {f0.v1 * (shq8_us[0] * xsc), f0.v2 * (shq8_us[1] * xsc)};
                const float64_pair_t p1 = {f1.v1 * (shq8_us[2] * xsc), f1.v2 * (shq8_us[3] * xsc)};
                const float64_pair_t p2 = {f2.v1 * (shq8_us[4] * xsc), f2.v2 * (shq8_us[5] * xsc)};
                const float64_pair_t p3 = {f3.v1 * (shq8_us[6] * xsc), f3.v2 * (shq8_us[7] * xsc)};
                u0 = v_convert_f32_to_bf16_all_b(p0); u1 = v_convert_f32_to_bf16_all_b(p1);
                u2 = v_convert_f32_to_bf16_all_b(p2); u3 = v_convert_f32_to_bf16_all_b(p3);
            }
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, s0, s1, s2, s3);
            const bfloat128 a0 = (g0 * s0) * u0, a1 = (g1 * s1) * u1;
            const bfloat128 a2 = (g2 * s2) * u2, a3 = (g3 * s3) * u3;
            const int b = sub << 2;
            shq8_a[b + 0] = a0; shq8_a[b + 1] = a1; shq8_a[b + 2] = a2; shq8_a[b + 3] = a3;
            mx_pair[sub] = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(a0), v_bf16_abs_b(a1)),
                                        v_bf16_max_b(v_bf16_abs_b(a2), v_bf16_abs_b(a3)));
        }

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx_pair[0]);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mx_pair[1]);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2), mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        SHQ8_MAX64_2(ma64, mb64, c4, c2, c1);
        const float64 sca = (ma64 + 1e-8f) * (1.0f / 240.0f);
        const float64 scb = (mb64 + 1e-8f) * (1.0f / 240.0f);
        float64 ia = as_float64((int64)0x7ef311c3 - as_int64(sca));
        float64 ib = as_float64((int64)0x7ef311c3 - as_int64(scb));
        ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
        ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
        const float64_pair_t ipa = {ia, ia}, ipb = {ib, ib};
        const bfloat128 iba = v_convert_f32_to_bf16_all_b(ipa);
        const bfloat128 ibb = v_convert_f32_to_bf16_all_b(ipb);
        int5 oa0 = {0, t, 0, 0, 0}, oa1 = {256, t, 0, 0, 0};
        int5 ob0 = {0, t + 1, 0, 0, 0}, ob1 = {256, t + 1, 0, 0, 0};
        v_f32_st_tnsr(oa0, sh_act_sc, sca);
        v_f32_st_tnsr(ob0, sh_act_sc, scb);
        minifloat256 q0a, q1a, q0b, q1b;
        SHQ8_PAIR256_2(shq8_a[0] * iba, shq8_a[1] * iba, shq8_a[2] * iba, shq8_a[3] * iba, q0a, q1a);
        SHQ8_PAIR256_2(shq8_a[4] * ibb, shq8_a[5] * ibb, shq8_a[6] * ibb, shq8_a[7] * ibb, q0b, q1b);
        v_f8_st_tnsr(oa0, sh_act_f8, q0a); v_f8_st_tnsr(oa1, sh_act_f8, q1a);
        v_f8_st_tnsr(ob0, sh_act_f8, q0b); v_f8_st_tnsr(ob1, sh_act_f8, q1b);
    }
}
