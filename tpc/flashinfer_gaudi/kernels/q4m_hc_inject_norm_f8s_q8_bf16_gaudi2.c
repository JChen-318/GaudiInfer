// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Synapse Prefill ZERO-SPILL 2-Token Fused FP8-Rescale (BF16 natural scale!) + HC Injection + Group RMSNorm + FP8 Quant!
// Kills ALL 40 standalone [T, 2048] FP8 MME epilogue rescale passes on gdn.out (30L) + attn.o (10L)!
// Tensors (dim 0 fastest):
//   h       bf16 [8192, T]
//   y_raw   bf16 [2048, T]   (raw output of fp8_gemm_raw!)
//   inj_raw bf16 [4, T]
//   norm_w  bf16 [8192]
//   y_sc    f32  [1, T]      (per-token FP8 activation scale of gdn.out / attn.o input)
//   y_sbf   bf16 [2048]      (natural BF16 per-channel FP8 weight scales)
//   h_out   bf16 [8192, T]
//   hn_out  bf16 [8192, T]
//   hn_f8   f8   [8192, T]
//   hn_sc   f32  [64, T]
// Index space: 2D [1, T]. Params: eps (f32).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 q4inqf_yv[16];     // 4 KiB
__local__ bfloat128 q4inqf_ysbf[16];   // 4 KiB (preloaded BF16 FP8 weight scales!)
__local__ bfloat128 q4inqf_nw[64];     // 16 KiB (pre-added bf16(1.0f + norm_w)!)
__local__ bfloat128 q4inqf_xva[64];    // 16 KiB (token A)
__local__ bfloat128 q4inqf_xvb[64];    // 16 KiB (token B)
__local__ bfloat128 q4inqf_wb[8];      // 2 KiB
__local__ float64   q4inqf_gv[4];      // 1 KiB
__local__ float64   q4inqf_acc[2];     // 512 B
__local__ bfloat128 q4inqf_invb[8];    // 2 KiB
__local__ bfloat128 q4inqf_tab[2];     // 512 B
__local__ uchar256  q4inqf_sh[3];      // 768 B -> total 62.75 KiB <= 80 KiB VLM!

#define Q4INQF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define Q4INQF_MAX64_2(XA, XB, C4, C2, C1) do {                                                     \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 1, 0, 3, 2, Q4INQF_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 1, 0, 3, 2, Q4INQF_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_dual_group_all_b((XA), 0xffffffff, 2, 3, 0, 1, Q4INQF_ALL_DG, (XA))); \
        (XB) = v_f32_max_b((XB), v_f32_mov_dual_group_all_b((XB), 0xffffffff, 2, 3, 0, 1, Q4INQF_ALL_DG, (XB))); \
        (XA) = v_f32_max_b((XA), v_f32_mov_group_b((XA), 0xffffffff, 63, (XA)));                    \
        (XB) = v_f32_max_b((XB), v_f32_mov_group_b((XB), 0xffffffff, 63, (XB)));                    \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C4), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C4), 0, (XB)));                             \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C2), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C2), 0, (XB)));                             \
        (XA) = v_f32_max_b((XA), v_f32_shuffle_b((XA), (C1), 0, (XA)));                             \
        (XB) = v_f32_max_b((XB), v_f32_shuffle_b((XB), (C1), 0, (XB)));                             \
    } while (0)

static inline float64 q4inqf_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4INQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4INQF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define Q4INQF_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                           \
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

#define Q4INQF_BCAST_INV4(INV, DST_OFF) do {                                                        \
        const float64 _i0 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 0, 0, 0, 0, Q4INQF_ALL_DG, (INV)); \
        const float64 _i1 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 1, 1, 1, 1, Q4INQF_ALL_DG, (INV)); \
        const float64 _i2 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 2, 2, 2, 2, Q4INQF_ALL_DG, (INV)); \
        const float64 _i3 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 3, 3, 3, 3, Q4INQF_ALL_DG, (INV)); \
        const float64_pair_t _p0 = {_i0, _i0}, _p1 = {_i1, _i1}, _p2 = {_i2, _i2}, _p3 = {_i3, _i3}; \
        q4inqf_invb[(DST_OFF) + 0] = v_convert_f32_to_bf16_all_b(_p0);                              \
        q4inqf_invb[(DST_OFF) + 1] = v_convert_f32_to_bf16_all_b(_p1);                              \
        q4inqf_invb[(DST_OFF) + 2] = v_convert_f32_to_bf16_all_b(_p2);                              \
        q4inqf_invb[(DST_OFF) + 3] = v_convert_f32_to_bf16_all_b(_p3);                              \
    } while (0)

#define Q4INQF_STAGE1_TOK(TOK, WB_OFF, ACC_IDX, XV_ARR) do {                                        \
        int5 ysc_c_ = {0, (TOK), 0, 0, 0};                                                          \
        const bfloat128 xsb_ = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(ysc_c_, y_sc)); \
        _Pragma("loop_unroll(1)")                                                                   \
        for (int v = 0; v < 16; v += 4) {                                                           \
            const int c0 = v << 7;                                                                  \
            int5 yc0 = {c0, (TOK), 0, 0, 0}, yc1 = {c0 + 128, (TOK), 0, 0, 0};                      \
            int5 yc2 = {c0 + 256, (TOK), 0, 0, 0}, yc3 = {c0 + 384, (TOK), 0, 0, 0};                \
            const bfloat128 yr0 = v_bf16_ld_tnsr_b(yc0, y_raw, SW_L0CS);                            \
            const bfloat128 yr1 = v_bf16_ld_tnsr_b(yc1, y_raw, SW_L0CS);                            \
            const bfloat128 yr2 = v_bf16_ld_tnsr_b(yc2, y_raw, SW_L0CS);                            \
            const bfloat128 yr3 = v_bf16_ld_tnsr_b(yc3, y_raw, SW_L0CS);                            \
            q4inqf_yv[v + 0] = yr0 * (q4inqf_ysbf[v + 0] * xsb_);                                   \
            q4inqf_yv[v + 1] = yr1 * (q4inqf_ysbf[v + 1] * xsb_);                                   \
            q4inqf_yv[v + 2] = yr2 * (q4inqf_ysbf[v + 2] * xsb_);                                   \
            q4inqf_yv[v + 3] = yr3 * (q4inqf_ysbf[v + 3] * xsb_);                                   \
        }                                                                                           \
        int5 hc0 = {0, (TOK), 0, 0, 0},   hc1 = {128, (TOK), 0, 0, 0};                              \
        int5 hc2 = {256, (TOK), 0, 0, 0}, hc3 = {384, (TOK), 0, 0, 0};                              \
        bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);   \
        bfloat128 h2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);   \
        _Pragma("loop_unroll(1)")                                                                   \
        for (int g = 0; g < 4; ++g) {                                                               \
            const int base = g << 11, woff = g << 4;                                                \
            const bfloat128 wb = q4inqf_wb[(WB_OFF) + g];                                           \
            float128 s0 = {0}, s1 = {0};                                                            \
            _Pragma("loop_unroll(1)")                                                               \
            for (int v = 0; v < 16; v += 4) {                                                       \
                const int nb = base + ((v + 4) << 7);                                               \
                hc0[0] = nb; hc1[0] = nb + 128; hc2[0] = nb + 256; hc3[0] = nb + 384;               \
                const bfloat128 nh0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), nh1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS); \
                const bfloat128 nh2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS), nh3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS); \
                const bfloat128 o0 = v_bf16_mac_b(q4inqf_yv[v + 0], wb, h0);                        \
                const bfloat128 o1 = v_bf16_mac_b(q4inqf_yv[v + 1], wb, h1);                        \
                const bfloat128 o2 = v_bf16_mac_b(q4inqf_yv[v + 2], wb, h2);                        \
                const bfloat128 o3 = v_bf16_mac_b(q4inqf_yv[v + 3], wb, h3);                        \
                (XV_ARR)[woff + v + 0] = o0; (XV_ARR)[woff + v + 1] = o1;                           \
                (XV_ARR)[woff + v + 2] = o2; (XV_ARR)[woff + v + 3] = o3;                           \
                const int ob = base + (v << 7);                                                     \
                int5 oc0 = {ob, (TOK), 0, 0, 0}, oc1 = {ob + 128, (TOK), 0, 0, 0};                  \
                int5 oc2 = {ob + 256, (TOK), 0, 0, 0}, oc3 = {ob + 384, (TOK), 0, 0, 0};            \
                v_bf16_st_tnsr(oc0, h_out, o0); v_bf16_st_tnsr(oc1, h_out, o1);                     \
                v_bf16_st_tnsr(oc2, h_out, o2); v_bf16_st_tnsr(oc3, h_out, o3);                     \
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0); s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);     \
                s0 = v_bf16_mac_acc32_b(o2, o2, s0, 0); s1 = v_bf16_mac_acc32_b(o3, o3, s1, 0);     \
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;                                             \
            }                                                                                       \
            float64 gv = (s0.v1 + s1.v1) + (s0.v2 + s1.v2);                                         \
            gv += v_f32_mov_dual_group_all_b(gv, 0xffffffff, 1, 0, 3, 2, Q4INQF_ALL_DG, gv);        \
            gv += v_f32_mov_dual_group_all_b(gv, 0xffffffff, 2, 3, 0, 1, Q4INQF_ALL_DG, gv);        \
            q4inqf_gv[g] = gv;                                                                      \
        }                                                                                           \
        float64 _acc = q4inqf_gv[0];                                                                \
        _acc = v_f32_mov_dual_group_b(q4inqf_gv[1], 0xffffffff, 0, 1, MkWr(1, 1), _acc);            \
        _acc = v_f32_mov_dual_group_b(q4inqf_gv[2], 0xffffffff, 0, 2, MkWr(1, 1), _acc);            \
        _acc = v_f32_mov_dual_group_b(q4inqf_gv[3], 0xffffffff, 0, 3, MkWr(1, 1), _acc);            \
        q4inqf_acc[(ACC_IDX)] = _acc;                                                               \
    } while (0)

#define Q4INQF_STAGE3_TOK(TOK, INV_OFF, XV_ARR, MX_OUT) do {                                        \
        bfloat128 _mx0 = (bfloat128)0, _mx1 = (bfloat128)0;                                         \
        bfloat128 _mx2 = (bfloat128)0, _mx3 = (bfloat128)0;                                         \
        _Pragma("loop_unroll(1)")                                                                   \
        for (int g = 0; g < 4; ++g) {                                                               \
            const bfloat128 invb = q4inqf_invb[(INV_OFF) + g];                                      \
            const int woff = g << 4, base = g << 11;                                                \
            _Pragma("loop_unroll(1)")                                                               \
            for (int i = 0; i < 16; i += 4) {                                                       \
                const bfloat128 nb0 = ((XV_ARR)[woff + i + 0] * invb) * q4inqf_nw[woff + i + 0];    \
                const bfloat128 nb1 = ((XV_ARR)[woff + i + 1] * invb) * q4inqf_nw[woff + i + 1];    \
                const bfloat128 nb2 = ((XV_ARR)[woff + i + 2] * invb) * q4inqf_nw[woff + i + 2];    \
                const bfloat128 nb3 = ((XV_ARR)[woff + i + 3] * invb) * q4inqf_nw[woff + i + 3];    \
                const int ob = base + (i << 7);                                                     \
                int5 nc0 = {ob, (TOK), 0, 0, 0}, nc1 = {ob + 128, (TOK), 0, 0, 0};                  \
                int5 nc2 = {ob + 256, (TOK), 0, 0, 0}, nc3 = {ob + 384, (TOK), 0, 0, 0};            \
                v_bf16_st_tnsr(nc0, hn_out, nb0); v_bf16_st_tnsr(nc1, hn_out, nb1);                 \
                v_bf16_st_tnsr(nc2, hn_out, nb2); v_bf16_st_tnsr(nc3, hn_out, nb3);                 \
                (XV_ARR)[woff + i + 0] = nb0; (XV_ARR)[woff + i + 1] = nb1;                         \
                (XV_ARR)[woff + i + 2] = nb2; (XV_ARR)[woff + i + 3] = nb3;                         \
                _mx0 = v_bf16_max_b(_mx0, v_bf16_abs_b(nb0));                                       \
                _mx1 = v_bf16_max_b(_mx1, v_bf16_abs_b(nb1));                                       \
                _mx2 = v_bf16_max_b(_mx2, v_bf16_abs_b(nb2));                                       \
                _mx3 = v_bf16_max_b(_mx3, v_bf16_abs_b(nb3));                                       \
            }                                                                                       \
        }                                                                                           \
        (MX_OUT) = v_bf16_max_b(v_bf16_max_b(_mx0, _mx1), v_bf16_max_b(_mx2, _mx3));                \
    } while (0)

void main(tensor h, tensor y_raw, tensor inj_raw, tensor norm_w, tensor y_sc, tensor y_sbf,
          tensor h_out, tensor hn_out, tensor hn_f8, tensor hn_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float inv_gs = 1.0f / 2048.0f;

    {
        bfloat128 t0, t1;
        bf16_sig_lut_init(&t0, &t1);
        q4inqf_tab[0] = t0;
        q4inqf_tab[1] = t1;
    }

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4inqf_sh[0] = *((uchar256*)&c4u);
    q4inqf_sh[1] = *((uchar256*)&c2u);
    q4inqf_sh[2] = *((uchar256*)&c1u);
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    #pragma loop_unroll(1)
    for (int v = 0; v < 16; ++v) {
        int5 sc = {v << 7, 0, 0, 0, 0};
        q4inqf_ysbf[v] = v_bf16_ld_tnsr_b(sc, y_sbf);
    }

    #pragma loop_unroll(1)
    for (int i = 0; i < 64; i += 2) {
        int5 w0 = {i << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(w0, norm_w));
        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(w1, norm_w));
        const float64_pair_t p0 = {f0.v1 + 1.0f, f0.v2 + 1.0f};
        const float64_pair_t p1 = {f1.v1 + 1.0f, f1.v2 + 1.0f};
        q4inqf_nw[i + 0] = v_convert_f32_to_bf16_all_b(p0);
        q4inqf_nw[i + 1] = v_convert_f32_to_bf16_all_b(p1);
    }

    int t = start[1];
    #pragma loop_unroll(1)
    for (; t + 1 < end[1]; t += 2) {
        const int ta = t, tb = t + 1;
        {
            int5 ia = {0, ta, 0, 0, 0}, ib = {0, tb, 0, 0, 0};
            const bf16 ra0 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 1; const bf16 ra1 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 2; const bf16 ra2 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 3; const bf16 ra3 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            const bf16 rb0 = s_bf16_ld_g((__global__ bf16*)gen_addr(ib, inj_raw));
            ib[0] = 1; const bf16 rb1 = s_bf16_ld_g((__global__ bf16*)gen_addr(ib, inj_raw));
            ib[0] = 2; const bf16 rb2 = s_bf16_ld_g((__global__ bf16*)gen_addr(ib, inj_raw));
            ib[0] = 3; const bf16 rb3 = s_bf16_ld_g((__global__ bf16*)gen_addr(ib, inj_raw));
            const bfloat128 tab0 = q4inqf_tab[0], tab1 = q4inqf_tab[1];
            const bfloat128 two_b = (bfloat128)(bf16)2.0f;
            {
                const bfloat128 a0 = (bfloat128)(bf16)((float)ra0 * 0.25f);
                const bfloat128 a1 = (bfloat128)(bf16)((float)ra1 * 0.25f);
                const bfloat128 a2 = (bfloat128)(bf16)((float)ra2 * 0.25f);
                const bfloat128 a3 = (bfloat128)(bf16)((float)ra3 * 0.25f);
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT(a0, a1, a2, a3, tab0, tab1, s0, s1, s2, s3);
                q4inqf_wb[0] = s0 * two_b; q4inqf_wb[1] = s1 * two_b; q4inqf_wb[2] = s2 * two_b; q4inqf_wb[3] = s3 * two_b;
            }
            {
                const bfloat128 b0 = (bfloat128)(bf16)((float)rb0 * 0.25f);
                const bfloat128 b1 = (bfloat128)(bf16)((float)rb1 * 0.25f);
                const bfloat128 b2 = (bfloat128)(bf16)((float)rb2 * 0.25f);
                const bfloat128 b3 = (bfloat128)(bf16)((float)rb3 * 0.25f);
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT(b0, b1, b2, b3, tab0, tab1, s0, s1, s2, s3);
                q4inqf_wb[4] = s0 * two_b; q4inqf_wb[5] = s1 * two_b; q4inqf_wb[6] = s2 * two_b; q4inqf_wb[7] = s3 * two_b;
            }
        }

        Q4INQF_STAGE1_TOK(ta, 0, 0, q4inqf_xva);
        Q4INQF_STAGE1_TOK(tb, 4, 1, q4inqf_xvb);

        float64 acca = q4inqf_acc[0], accb = q4inqf_acc[1];
        acca += v_f32_mov_group_b(acca, 0xffffffff, grps_, acca);
        accb += v_f32_mov_group_b(accb, 0xffffffff, grps_, accb);
        acca += v_f32_shuffle_b(acca, q4inqf_sh[0], 0, acca); accb += v_f32_shuffle_b(accb, q4inqf_sh[0], 0, accb);
        acca += v_f32_shuffle_b(acca, q4inqf_sh[1], 0, acca); accb += v_f32_shuffle_b(accb, q4inqf_sh[1], 0, accb);
        acca += v_f32_shuffle_b(acca, q4inqf_sh[2], 0, acca); accb += v_f32_shuffle_b(accb, q4inqf_sh[2], 0, accb);
        acca = v_f32_mac_b(acca, (float64)inv_gs, (float64)eps);
        accb = v_f32_mac_b(accb, (float64)inv_gs, (float64)eps);
        float64 inva = as_float64((int64)0x5f3759df - (as_int64(acca) >> 1));
        float64 invb = as_float64((int64)0x5f3759df - (as_int64(accb) >> 1));
        const float64 haa = 0.5f * acca, hab = 0.5f * accb;
        inva = inva * (1.5f - haa * inva * inva); invb = invb * (1.5f - hab * invb * invb);
        inva = inva * (1.5f - haa * inva * inva); invb = invb * (1.5f - hab * invb * invb);
        inva = inva * (1.5f - haa * inva * inva); invb = invb * (1.5f - hab * invb * invb);
        Q4INQF_BCAST_INV4(inva, 0);
        Q4INQF_BCAST_INV4(invb, 4);

        bfloat128 mxa, mxb;
        Q4INQF_STAGE3_TOK(ta, 0, q4inqf_xva, mxa);
        Q4INQF_STAGE3_TOK(tb, 4, q4inqf_xvb, mxb);

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mxa);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mxb);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2), mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        Q4INQF_MAX64_2(ma64, mb64, q4inqf_sh[0], q4inqf_sh[1], q4inqf_sh[2]);
        const float64 sca = (ma64 + 1e-8f) * (1.0f / 240.0f);
        const float64 scb = (mb64 + 1e-8f) * (1.0f / 240.0f);
        float64 ia = as_float64((int64)0x7ef311c3 - as_int64(sca));
        float64 ib = as_float64((int64)0x7ef311c3 - as_int64(scb));
        ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
        ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
        ia = ia * (2.0f - sca * ia); ib = ib * (2.0f - scb * ib);
        const float64_pair_t ipa = {ia, ia}, ipb = {ib, ib};
        const bfloat128 iba = v_convert_f32_to_bf16_all_b(ipa);
        const bfloat128 ibb = v_convert_f32_to_bf16_all_b(ipb);
        int5 scca = {0, ta, 0, 0, 0}, sccb = {0, tb, 0, 0, 0};
        v_f32_st_tnsr(scca, hn_sc, sca);
        v_f32_st_tnsr(sccb, hn_sc, scb);
        #pragma loop_unroll(1)
        for (int p = 0; p < 32; ++p) {
            minifloat256 qa, qb;
            Q4INQF_PAIR256_2(q4inqf_xva[p * 2] * iba, q4inqf_xva[p * 2 + 1] * iba,
                             q4inqf_xvb[p * 2] * ibb, q4inqf_xvb[p * 2 + 1] * ibb, qa, qb);
            int5 oa = {p << 8, ta, 0, 0, 0}, ob = {p << 8, tb, 0, 0, 0};
            v_f8_st_tnsr(oa, hn_f8, qa);
            v_f8_st_tnsr(ob, hn_f8, qb);
        }
    }
    if (t < end[1]) {
        {
            int5 ia = {0, t, 0, 0, 0};
            const bf16 ra0 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 1; const bf16 ra1 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 2; const bf16 ra2 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            ia[0] = 3; const bf16 ra3 = s_bf16_ld_g((__global__ bf16*)gen_addr(ia, inj_raw));
            const bfloat128 a0 = (bfloat128)(bf16)((float)ra0 * 0.25f);
            const bfloat128 a1 = (bfloat128)(bf16)((float)ra1 * 0.25f);
            const bfloat128 a2 = (bfloat128)(bf16)((float)ra2 * 0.25f);
            const bfloat128 a3 = (bfloat128)(bf16)((float)ra3 * 0.25f);
            const bfloat128 tab0 = q4inqf_tab[0], tab1 = q4inqf_tab[1];
            const bfloat128 two_b = (bfloat128)(bf16)2.0f;
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT(a0, a1, a2, a3, tab0, tab1, s0, s1, s2, s3);
            q4inqf_wb[0] = s0 * two_b; q4inqf_wb[1] = s1 * two_b; q4inqf_wb[2] = s2 * two_b; q4inqf_wb[3] = s3 * two_b;
        }

        Q4INQF_STAGE1_TOK(t, 0, 0, q4inqf_xva);
        float64 acc = q4inqf_acc[0];
        acc += v_f32_mov_group_b(acc, 0xffffffff, grps_, acc);
        acc += v_f32_shuffle_b(acc, q4inqf_sh[0], 0, acc);
        acc += v_f32_shuffle_b(acc, q4inqf_sh[1], 0, acc);
        acc += v_f32_shuffle_b(acc, q4inqf_sh[2], 0, acc);
        acc = v_f32_mac_b(acc, (float64)inv_gs, (float64)eps);
        float64 inv = as_float64((int64)0x5f3759df - (as_int64(acc) >> 1));
        const float64 ha = 0.5f * acc;
        inv = inv * (1.5f - ha * inv * inv);
        inv = inv * (1.5f - ha * inv * inv);
        inv = inv * (1.5f - ha * inv * inv);
        Q4INQF_BCAST_INV4(inv, 0);

        bfloat128 mx;
        Q4INQF_STAGE3_TOK(t, 0, q4inqf_xva, mx);

        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mx);
        const float64 m64 = q4inqf_max64(v_f32_max_b(mf.v1, mf.v2), q4inqf_sh[0], q4inqf_sh[1], q4inqf_sh[2]);
        const float64 sc = (m64 + 1e-8f) * (1.0f / 240.0f);
        float64 iv = as_float64((int64)0x7ef311c3 - as_int64(sc));
        iv = iv * (2.0f - sc * iv); iv = iv * (2.0f - sc * iv); iv = iv * (2.0f - sc * iv);
        const float64_pair_t ip = {iv, iv};
        const bfloat128 ib = v_convert_f32_to_bf16_all_b(ip);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, hn_sc, sc);
        #pragma loop_unroll(1)
        for (int p = 0; p < 32; p += 2) {
            minifloat256 q0, q1;
            Q4INQF_PAIR256_2(q4inqf_xva[p * 2] * ib,       q4inqf_xva[p * 2 + 1] * ib,
                             q4inqf_xva[(p + 1) * 2] * ib, q4inqf_xva[(p + 1) * 2 + 1] * ib, q0, q1);
            int5 o0 = {p << 8, t, 0, 0, 0}, o1 = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(o0, hn_f8, q0);
            v_f8_st_tnsr(o1, hn_f8, q1);
        }
    }
}
