// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp/Qwen4Moe Fused Hyper-Connection input mix + FP8 E4M3 row-quant (COMPACT <=11 KiB .text for 16 KiB TPC I-Cache!).
// Single channel-outer 4-stream VRF SWP loop (ZERO hmq_acc spills, ZERO duplicate code blocks!).
// Supports H=2048 (NC=16) and H=2560 (NC=20) seamlessly.
// Tensors (dim 0 fastest): hn bf16 [4*H, T], u_raw bf16 [4*H, T], mixed bf16 [H, T], xq_f8 f8 [H, T], xq_sc f32 [64, T].
// Index space: [T]. Params: write_bf16 (i32: 0 or 1).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 hmq_va[20];   // 5 KiB
__local__ uchar256  hmq_sh[3];    // 0.75 KiB

#define HMQ_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 hmq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, HMQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, HMQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define HMQ_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                             \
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

void main(tensor hn, tensor u_raw, tensor mixed, tensor xq_f8, tensor xq_sc, int write_bf16)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(mixed, 0);
    const int H2     = H << 1, H3 = H + H2, NC = H >> 7, NP = NC >> 1;
    const int wbf    = write_bf16;

    bfloat128 tab0, tab1;
    bf16_sig_lut_qtr_init(&tab0, &tab1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    hmq_sh[0] = *((uchar256*)&c4u);
    hmq_sh[1] = *((uchar256*)&c2u);
    hmq_sh[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 c0 = {0, t, 0, 0, 0}, c1 = {H, t, 0, 0, 0}, c2 = {H2, t, 0, 0, 0}, c3 = {H3, t, 0, 0, 0};
        bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS), u1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
        bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS), u3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
        bfloat128 h0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS),    h1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
        bfloat128 h2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS),    h3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
        bfloat128 mx = (bfloat128)0;

        #pragma loop_unroll(1)
        for (int cg = 0; cg < NC; ++cg) {
            const int col = cg << 7;
            bfloat128 s0, s1, s2, s3;
            BF16_SIG4_LUT_QTR(u0, u1, u2, u3, tab0, tab1, s0, s1, s2, s3);
            if (cg + 1 < NC) {
                const int ncol = (cg + 1) << 7;
                c0[0] = ncol; c1[0] = H + ncol; c2[0] = H2 + ncol; c3[0] = H3 + ncol;
                u0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS); u1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
                u2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS); u3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
            }
            float128 pa0 = {0}, pa1 = {0};
            pa0 = v_bf16_mac_acc32_b(s0, h0, pa0, 0);
            pa1 = v_bf16_mac_acc32_b(s1, h1, pa1, 0);
            pa0 = v_bf16_mac_acc32_b(s2, h2, pa0, 0);
            pa1 = v_bf16_mac_acc32_b(s3, h3, pa1, 0);
            if (cg + 1 < NC) {
                h0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS); h1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
                h2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS); h3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
            }
            float64_pair_t pf = {pa0.v1 + pa1.v1, pa0.v2 + pa1.v2};
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(pf);
            hmq_va[cg] = xb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(xb));
            if (wbf) { int5 oc = {col, t, 0, 0, 0}; v_bf16_st_tnsr(oc, mixed, xb); }
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        const float64 mx64 = hmq_max64(v_f32_max_b(mxf.v1, mxf.v2), hmq_sh[0], hmq_sh[1], hmq_sh[2]);
        const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, xq_sc, sc_v);

        #pragma loop_unroll(1)
        for (int p = 0; p < NP; p += 2) {
            minifloat256 f0, f1;
            HMQ_PAIR256_2(hmq_va[p * 2] * inv_b,       hmq_va[p * 2 + 1] * inv_b,
                          hmq_va[(p + 1) * 2] * inv_b, hmq_va[(p + 1) * 2 + 1] * inv_b, f0, f1);
            int5 oc0 = {p << 8, t, 0, 0, 0}, oc1 = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc0, xq_f8, f0);
            v_f8_st_tnsr(oc1, xq_f8, f1);
        }
    }
}
