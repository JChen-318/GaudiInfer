// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Fused HC Up FP8-Rescale + 4-Stream Mix + Per-Row FP8 Quant + Fused mlp.sh_gate Dot Product!
// Stream-outer 16 KiB contiguous linear sweep on u_raw & hn with 8-load (2 KiB) SWP -> ZERO spills, ~2 TB/s HBM!
// Tensors (dim 0 fastest):
//   hn        bf16 [4*H, T]
//   u_raw     bf16 [4*H, T]
//   d1_sc     f32  [64, T]     (may alias xq_sc; read before overwrite!)
//   w_up_bf16 bf16 [4*H]       (natural BF16 per-channel FP8 weight scales)
//   w_shg     bf16 [H]         (mlp.sh_gate weight vector)
//   xq_f8     f8   [H, T]
//   xq_sc     f32  [64, T]
//   mlp_shg   bf16 [T]         (output scalar gate per token in SRAM)
// Index space: [T/2] (each work item = 2 tokens (2p, 2p+1); T always even!). Params: none.
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 hmsh_v[32];    // 2 tokens x 16 vectors (8 KiB VLM)
__local__ bfloat128 hmsh_wup[64];  // 16 KiB VLM (linear [0..63])
__local__ bfloat128 hmsh_wshg[16]; // 4 KiB VLM
__local__ float128  hmsh_acc[16];  // 8 KiB VLM (F32 stream accumulator)
__local__ uchar256  hmsh_sh[3];    // 0.75 KiB VLM (c4, c2, c1 -> total 36.75 KiB <= 80 KiB VLM!)

#define HMSH_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define HMSH_MAX_SUM_2(MA, MB, SA, SB, C4, C2, C1) do {                                            \
        (MA) = v_f32_max_b((MA), v_f32_mov_dual_group_all_b((MA), 0xffffffff, 1, 0, 3, 2, HMSH_ALL_DG, (MA))); \
        (MB) = v_f32_max_b((MB), v_f32_mov_dual_group_all_b((MB), 0xffffffff, 1, 0, 3, 2, HMSH_ALL_DG, (MB))); \
        (SA) += v_f32_mov_dual_group_all_b((SA), 0xffffffff, 1, 0, 3, 2, HMSH_ALL_DG, (SA));       \
        (SB) += v_f32_mov_dual_group_all_b((SB), 0xffffffff, 1, 0, 3, 2, HMSH_ALL_DG, (SB));       \
        (MA) = v_f32_max_b((MA), v_f32_mov_dual_group_all_b((MA), 0xffffffff, 2, 3, 0, 1, HMSH_ALL_DG, (MA))); \
        (MB) = v_f32_max_b((MB), v_f32_mov_dual_group_all_b((MB), 0xffffffff, 2, 3, 0, 1, HMSH_ALL_DG, (MB))); \
        (SA) += v_f32_mov_dual_group_all_b((SA), 0xffffffff, 2, 3, 0, 1, HMSH_ALL_DG, (SA));       \
        (SB) += v_f32_mov_dual_group_all_b((SB), 0xffffffff, 2, 3, 0, 1, HMSH_ALL_DG, (SB));       \
        (MA) = v_f32_max_b((MA), v_f32_mov_group_b((MA), 0xffffffff, 63, (MA)));                   \
        (MB) = v_f32_max_b((MB), v_f32_mov_group_b((MB), 0xffffffff, 63, (MB)));                   \
        (SA) += v_f32_mov_group_b((SA), 0xffffffff, 63, (SA));                                     \
        (SB) += v_f32_mov_group_b((SB), 0xffffffff, 63, (SB));                                     \
        (MA) = v_f32_max_b((MA), v_f32_shuffle_b((MA), (C4), 0, (MA)));                            \
        (MB) = v_f32_max_b((MB), v_f32_shuffle_b((MB), (C4), 0, (MB)));                            \
        (SA) += v_f32_shuffle_b((SA), (C4), 0, (SA));                                              \
        (SB) += v_f32_shuffle_b((SB), (C4), 0, (SB));                                              \
        (MA) = v_f32_max_b((MA), v_f32_shuffle_b((MA), (C2), 0, (MA)));                            \
        (MB) = v_f32_max_b((MB), v_f32_shuffle_b((MB), (C2), 0, (MB)));                            \
        (SA) += v_f32_shuffle_b((SA), (C2), 0, (SA));                                              \
        (SB) += v_f32_shuffle_b((SB), (C2), 0, (SB));                                              \
        (MA) = v_f32_max_b((MA), v_f32_shuffle_b((MA), (C1), 0, (MA)));                            \
        (MB) = v_f32_max_b((MB), v_f32_shuffle_b((MB), (C1), 0, (MB)));                            \
        (SA) += v_f32_shuffle_b((SA), (C1), 0, (SA));                                              \
        (SB) += v_f32_shuffle_b((SB), (C1), 0, (SB));                                              \
    } while (0)

#define HMSH_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                            \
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

void main(tensor hn, tensor u_raw, tensor d1_sc, tensor w_up_bf16, tensor w_shg,
          tensor xq_f8, tensor xq_sc, tensor mlp_shg)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int NP = 8;

    // Preload w_up_bf16 (16 KiB, LINEAR order!) + w_shg (4 KiB) ONCE into VLM!
    #pragma loop_unroll(1)
    for (int i = 0; i < 64; i += 4) {
        int5 w0 = {(i + 0) << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        int5 w2 = {(i + 2) << 7, 0, 0, 0, 0}, w3 = {(i + 3) << 7, 0, 0, 0, 0};
        hmsh_wup[i + 0] = v_bf16_ld_tnsr_b(w0, w_up_bf16);
        hmsh_wup[i + 1] = v_bf16_ld_tnsr_b(w1, w_up_bf16);
        hmsh_wup[i + 2] = v_bf16_ld_tnsr_b(w2, w_up_bf16);
        hmsh_wup[i + 3] = v_bf16_ld_tnsr_b(w3, w_up_bf16);
    }
    #pragma loop_unroll(1)
    for (int i = 0; i < 16; i += 4) {
        int5 w0 = {(i + 0) << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        int5 w2 = {(i + 2) << 7, 0, 0, 0, 0}, w3 = {(i + 3) << 7, 0, 0, 0, 0};
        hmsh_wshg[i + 0] = v_bf16_ld_tnsr_b(w0, w_shg);
        hmsh_wshg[i + 1] = v_bf16_ld_tnsr_b(w1, w_shg);
        hmsh_wshg[i + 2] = v_bf16_ld_tnsr_b(w2, w_shg);
        hmsh_wshg[i + 3] = v_bf16_ld_tnsr_b(w3, w_shg);
    }

    bfloat128 tab0, tab1;
    bf16_sig_lut_qtr_init(&tab0, &tab1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    hmsh_sh[0] = *((uchar256*)&c4u);
    hmsh_sh[1] = *((uchar256*)&c2u);
    hmsh_sh[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int pr = start[0]; pr < end[0]; ++pr) {
        const int t = pr << 1;
        bfloat128 mx_pair[2];
        float64   shg_pair[2];

        #pragma loop_unroll(1)
        for (int sub = 0; sub < 2; ++sub) {
            const int tok = t + sub;
            const int vbase = sub << 4;
            int5 dsc_c = {0, tok, 0, 0, 0};
            const float64 dsc_f = v_f32_ld_tnsr_b(dsc_c, d1_sc, SW_L0CS);
            int5 c0 = {0, tok, 0, 0, 0}, c1 = {128, tok, 0, 0, 0};
            int5 c2 = {256, tok, 0, 0, 0}, c3 = {384, tok, 0, 0, 0};
            bfloat128 ur0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS);
            bfloat128 ur1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
            bfloat128 ur2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS);
            bfloat128 ur3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
            bfloat128 h0  = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS);
            bfloat128 h1  = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
            bfloat128 h2  = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS);
            bfloat128 h3  = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
            const float64_pair_t dsc_p = {dsc_f, dsc_f};
            const bfloat128 dsc_b = v_convert_f32_to_bf16_all_b(dsc_p);
            const float128 f128z = {0};

            // Stream 0: k = 0..3 (cols 0..2047) -> write hmsh_acc[0..15] directly (0 VLM reads!)
            #pragma loop_unroll(1)
            for (int b = 0; b < 4; ++b) {
                const int wb = b << 2;
                const int ncol = (b + 1) << 9;
                const bfloat128 u0 = ur0 * (hmsh_wup[wb + 0] * dsc_b);
                const bfloat128 u1 = ur1 * (hmsh_wup[wb + 1] * dsc_b);
                const bfloat128 u2 = ur2 * (hmsh_wup[wb + 2] * dsc_b);
                const bfloat128 u3 = ur3 * (hmsh_wup[wb + 3] * dsc_b);
                c0[0] = ncol; c1[0] = ncol + 128; c2[0] = ncol + 256; c3[0] = ncol + 384;
                ur0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS);
                ur1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
                ur2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS);
                ur3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT_QTR(u0, u1, u2, u3, tab0, tab1, s0, s1, s2, s3);
                const bfloat128 nh0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS);
                const bfloat128 nh1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
                const bfloat128 nh2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS);
                const bfloat128 nh3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
                hmsh_acc[wb + 0] = v_bf16_mac_acc32_b(s0, h0, f128z, 0);
                hmsh_acc[wb + 1] = v_bf16_mac_acc32_b(s1, h1, f128z, 0);
                hmsh_acc[wb + 2] = v_bf16_mac_acc32_b(s2, h2, f128z, 0);
                hmsh_acc[wb + 3] = v_bf16_mac_acc32_b(s3, h3, f128z, 0);
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            }

            // Streams 1..2: k = 4..11 (cols 2048..6143) -> accumulate into hmsh_acc[0..15]
            #pragma loop_unroll(1)
            for (int k = 4; k < 12; ++k) {
                const int wb   = k << 2;
                const int base = (k & 3) << 2;
                const int ncol = (k + 1) << 9;
                const bfloat128 u0 = ur0 * (hmsh_wup[wb + 0] * dsc_b);
                const bfloat128 u1 = ur1 * (hmsh_wup[wb + 1] * dsc_b);
                const bfloat128 u2 = ur2 * (hmsh_wup[wb + 2] * dsc_b);
                const bfloat128 u3 = ur3 * (hmsh_wup[wb + 3] * dsc_b);
                c0[0] = ncol; c1[0] = ncol + 128; c2[0] = ncol + 256; c3[0] = ncol + 384;
                ur0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS);
                ur1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
                ur2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS);
                ur3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT_QTR(u0, u1, u2, u3, tab0, tab1, s0, s1, s2, s3);
                const bfloat128 nh0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS);
                const bfloat128 nh1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
                const bfloat128 nh2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS);
                const bfloat128 nh3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
                float128 a0 = hmsh_acc[base + 0], a1 = hmsh_acc[base + 1];
                a0 = v_bf16_mac_acc32_b(s0, h0, a0, 0);
                a1 = v_bf16_mac_acc32_b(s1, h1, a1, 0);
                hmsh_acc[base + 0] = a0; hmsh_acc[base + 1] = a1;
                a0 = hmsh_acc[base + 2]; a1 = hmsh_acc[base + 3];
                a0 = v_bf16_mac_acc32_b(s2, h2, a0, 0);
                a1 = v_bf16_mac_acc32_b(s3, h3, a1, 0);
                hmsh_acc[base + 2] = a0; hmsh_acc[base + 3] = a1;
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            }

            // Stream 3: k = 12..15 (cols 6144..8191) -> finish F32 acc -> BF16 + absmax + sh_gate dot!
            bfloat128 mx = (bfloat128)0;
            float128 sg0 = {0}, sg1 = {0};
            #pragma loop_unroll(1)
            for (int b = 0; b < 4; ++b) {
                const int k    = 12 + b;
                const int wb   = k << 2;
                const int base = b << 2;
                const bfloat128 u0 = ur0 * (hmsh_wup[wb + 0] * dsc_b);
                const bfloat128 u1 = ur1 * (hmsh_wup[wb + 1] * dsc_b);
                const bfloat128 u2 = ur2 * (hmsh_wup[wb + 2] * dsc_b);
                const bfloat128 u3 = ur3 * (hmsh_wup[wb + 3] * dsc_b);
                if (b < 3) {
                    const int ncol = (k + 1) << 9;
                    c0[0] = ncol; c1[0] = ncol + 128; c2[0] = ncol + 256; c3[0] = ncol + 384;
                    ur0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS);
                    ur1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
                    ur2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS);
                    ur3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
                }
                bfloat128 s0, s1, s2, s3;
                BF16_SIG4_LUT_QTR(u0, u1, u2, u3, tab0, tab1, s0, s1, s2, s3);
                bfloat128 nh0 = h0, nh1 = h1, nh2 = h2, nh3 = h3;
                if (b < 3) {
                    nh0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS);
                    nh1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
                    nh2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS);
                    nh3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
                }
                float128 a0 = hmsh_acc[base + 0], a1 = hmsh_acc[base + 1];
                a0 = v_bf16_mac_acc32_b(s0, h0, a0, 0);
                a1 = v_bf16_mac_acc32_b(s1, h1, a1, 0);
                const bfloat128 xb0 = v_convert_f32_to_bf16_all_b(a0);
                const bfloat128 xb1 = v_convert_f32_to_bf16_all_b(a1);
                a0 = hmsh_acc[base + 2]; a1 = hmsh_acc[base + 3];
                a0 = v_bf16_mac_acc32_b(s2, h2, a0, 0);
                a1 = v_bf16_mac_acc32_b(s3, h3, a1, 0);
                const bfloat128 xb2 = v_convert_f32_to_bf16_all_b(a0);
                const bfloat128 xb3 = v_convert_f32_to_bf16_all_b(a1);
                hmsh_v[vbase + base + 0] = xb0; hmsh_v[vbase + base + 1] = xb1;
                hmsh_v[vbase + base + 2] = xb2; hmsh_v[vbase + base + 3] = xb3;
                const bfloat128 m01 = v_bf16_max_b(v_bf16_abs_b(xb0), v_bf16_abs_b(xb1));
                const bfloat128 m23 = v_bf16_max_b(v_bf16_abs_b(xb2), v_bf16_abs_b(xb3));
                mx  = v_bf16_max_b(mx, v_bf16_max_b(m01, m23));
                sg0 = v_bf16_mac_acc32_b(xb0, hmsh_wshg[base + 0], sg0, 0);
                sg1 = v_bf16_mac_acc32_b(xb1, hmsh_wshg[base + 1], sg1, 0);
                sg0 = v_bf16_mac_acc32_b(xb2, hmsh_wshg[base + 2], sg0, 0);
                sg1 = v_bf16_mac_acc32_b(xb3, hmsh_wshg[base + 3], sg1, 0);
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            }
            mx_pair[sub]  = mx;
            shg_pair[sub] = (sg0.v1 + sg1.v1) + (sg0.v2 + sg1.v2);
        }

        // 4-way interleaved (ma64, mb64, sa64, sb64) reduction -> ZERO stall bubbles!
        const uchar256 c4 = hmsh_sh[0], c2 = hmsh_sh[1], c1 = hmsh_sh[2];
        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx_pair[0]);
        const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mx_pair[1]);
        float64 ma64 = v_f32_max_b(mfa.v1, mfa.v2);
        float64 mb64 = v_f32_max_b(mfb.v1, mfb.v2);
        float64 sa64 = shg_pair[0], sb64 = shg_pair[1];
        HMSH_MAX_SUM_2(ma64, mb64, sa64, sb64, c4, c2, c1);

        const float64_pair_t sgp = {sa64, sb64};
        int5 sgc = {t, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(sgc, mlp_shg, v_convert_f32_to_bf16_all_b(sgp), 1, 0);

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
        int5 sca_c = {0, t, 0, 0, 0}, scb_c = {0, t + 1, 0, 0, 0};
        v_f32_st_tnsr(sca_c, xq_sc, sca);
        v_f32_st_tnsr(scb_c, xq_sc, scb);
        #pragma loop_unroll(1)
        for (int p = 0; p < NP; ++p) {
            minifloat256 q0, q1;
            HMSH_PAIR256_2(hmsh_v[p * 2] * iba,      hmsh_v[p * 2 + 1] * iba,
                           hmsh_v[16 + p * 2] * ibb, hmsh_v[16 + p * 2 + 1] * ibb, q0, q1);
            int5 qa = {p << 8, t, 0, 0, 0}, qb = {p << 8, t + 1, 0, 0, 0};
            v_f8_st_tnsr(qa, xq_f8, q0);
            v_f8_st_tnsr(qb, xq_f8, q1);
        }
    }
}
