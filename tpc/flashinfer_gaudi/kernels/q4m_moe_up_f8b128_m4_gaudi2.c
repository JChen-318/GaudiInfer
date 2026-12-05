// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU + Per-128-Group FP8 Quant (m4 queue: cnt == 3 or 4, V3!).
// 2-deep scalar x prefetch (pa/pb = 8 k-steps = ~36 cyc ahead -> ZERO ld_g stall!) + 4-deep w0..w3 + ZERO branches!
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4MU4_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline minifloat q4mu4_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4mu4_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float64 q4mu4_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4MU4_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4MU4_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4mu4_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4MU4_EMIT(ACC, XS, GRP, JS, TS) do {                                                      \
        const float64 gv1_ = q4mu4_bf16r((ACC).v1 * (XS));                                         \
        const float64 gv2_ = q4mu4_bf16r((ACC).v3 * (XS));                                         \
        const float64 uv1_ = q4mu4_bf16r((ACC).v2 * (XS));                                         \
        const float64 uv2_ = q4mu4_bf16r((ACC).v4 * (XS));                                         \
        const float64 y1_  = (gv1_ * ink_sigmoid(gv1_)) * uv1_;                                    \
        const float64 y2_  = (gv2_ * ink_sigmoid(gv2_)) * uv2_;                                    \
        const float64 mx_  = q4mu4_max64(v_f32_max_b(v_f32_abs_b(y1_), v_f32_abs_b(y2_)));         \
        const float64 scv_ = (mx_ + 1e-8f) * (1.0f / 240.0f);                                      \
        float64 inv_ = as_float64((int64)0x7ef311c3 - as_int64(scv_));                             \
        inv_ = inv_ * (2.0f - scv_ * inv_);                                                        \
        inv_ = inv_ * (2.0f - scv_ * inv_);                                                        \
        inv_ = inv_ * (2.0f - scv_ * inv_);                                                        \
        float64_pair_t qr_ = {y1_ * inv_, y2_ * inv_};                                             \
        int5 oc_ = {0, (GRP), (JS), (TS), 0};                                                      \
        v_f8_st_tnsr(oc_, act_f8, q4mu4_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr_)));       \
        v_f32_st_tnsr(oc_, act_sc, scv_);                                                          \
    } while (0)

#define Q4MU4_SUB4(P0, P1, P2, P3, DO_W, DO_X) do {                                                \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b(w0, q4mu4_b2f8((P0)), b0, 0);                                        \
        b1 = v_f8_mac_acc32_b(w0, q4mu4_b2f8((P1)), b1, 0);                                        \
        b2 = v_f8_mac_acc32_b(w0, q4mu4_b2f8((P2)), b2, 0);                                        \
        b3 = v_f8_mac_acc32_b(w0, q4mu4_b2f8((P3)), b3, 0);                                        \
        if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS);                                        \
        b0 = v_f8_mac_acc32_b(w1, q4mu4_b2f8((P0) >> 8), b0, 0);                                   \
        b1 = v_f8_mac_acc32_b(w1, q4mu4_b2f8((P1) >> 8), b1, 0);                                   \
        b2 = v_f8_mac_acc32_b(w1, q4mu4_b2f8((P2) >> 8), b2, 0);                                   \
        b3 = v_f8_mac_acc32_b(w1, q4mu4_b2f8((P3) >> 8), b3, 0);                                   \
        if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);                                        \
        b0 = v_f8_mac_acc32_b(w2, q4mu4_b2f8((P0) >> 16), b0, 0);                                  \
        b1 = v_f8_mac_acc32_b(w2, q4mu4_b2f8((P1) >> 16), b1, 0);                                  \
        b2 = v_f8_mac_acc32_b(w2, q4mu4_b2f8((P2) >> 16), b2, 0);                                  \
        b3 = v_f8_mac_acc32_b(w2, q4mu4_b2f8((P3) >> 16), b3, 0);                                  \
        if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS);                                        \
        b0 = v_f8_mac_acc32_b(w3, q4mu4_b2f8((P0) >> 24), b0, 0);                                  \
        b1 = v_f8_mac_acc32_b(w3, q4mu4_b2f8((P1) >> 24), b1, 0);                                  \
        b2 = v_f8_mac_acc32_b(w3, q4mu4_b2f8((P2) >> 24), b2, 0);                                  \
        b3 = v_f8_mac_acc32_b(w3, q4mu4_b2f8((P3) >> 24), b3, 0);                                  \
        if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);                                        \
        if (DO_X) {                                                                                \
            xc0[0] += 4; xc1[0] += 4; xc2[0] += 4; xc3[0] += 4;                                    \
            (P0) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, x_f8));                      \
            (P1) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, x_f8));                      \
            (P2) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, x_f8));                      \
            (P3) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, x_f8));                      \
        }                                                                                          \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor u_m4, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w13_q, tensor w13_s, tensor act_f8, tensor act_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(w13_q, 1);
    const int KB     = K >> 7;
    const int NG     = get_dim_size(w13_q, 0) >> 8;
    const int MAX_M  = get_dim_size(u_tok, 0);
    const int MAX_U  = get_dim_size(u_exp, 0) - 1;
    const int u_sh   = (MAX_M <= 8) ? 5 : 6;
    const int k0_m   = (MAX_M <= 8) ? 7 : 15;

    int5 cnt_c = {MAX_U, 0, 0, 0, 0};
    const int C4 = s_i32_ld_g((__global__ int*)gen_addr(cnt_c, u_m4));
    const int WT = C4 * NG;

    for (int tid = start[0]; tid < end[0]; ++tid)
    #pragma loop_unroll(1)
    for (int wi = tid; wi < WT; wi += 24) {
        const int idx_u = wi / NG;
        const int grp   = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_m4));
        const int u   = code >> u_sh;
        const int k0  = (code >> 2) & k0_m;
        const int cnt = (code & 3) + 1;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
        int5 tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {(cnt > 3) ? (k0 + 3) : (k0 + 2), u, 0, 0, 0};
        const int ts0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
        const int js0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
        const int ts1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
        const int js1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
        const int ts2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
        const int js2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_slot));
        const int ts3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
        const int js3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_slot));
        const int n0  = grp << 8;

        int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0};
        int5 wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS);
        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS);
        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);

        int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
        int5 xc2 = {0, ts2, 0, 0, 0}, xc3 = {0, ts3, 0, 0, 0};
        unsigned int pa0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, x_f8));
        unsigned int pa1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, x_f8));
        unsigned int pa2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, x_f8));
        unsigned int pa3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, x_f8));
        xc0[0] = 4; xc1[0] = 4; xc2[0] = 4; xc3[0] = 4;
        unsigned int pb0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, x_f8));
        unsigned int pb1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, x_f8));
        unsigned int pb2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, x_f8));
        unsigned int pb3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, x_f8));

        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int kb = 0; kb < KB - 1; ++kb) {
            int5 scg = {grp << 1, kb, e, 0, 0}, scu = {(grp << 1) + 1, kb, e, 0, 0};
            const float sg_s = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
            const float su_s = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int ks = 0; ks < 128; ks += 8) {
                Q4MU4_SUB4(pa0, pa1, pa2, pa3, 1, 1);
                Q4MU4_SUB4(pb0, pb1, pb2, pb3, 1, 1);
            }
            const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
            a0.v1 = v_f32_mac_b(b0.v1, sg_b, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, sg_b, a1.v1);
            a2.v1 = v_f32_mac_b(b2.v1, sg_b, a2.v1); a3.v1 = v_f32_mac_b(b3.v1, sg_b, a3.v1);
            a0.v2 = v_f32_mac_b(b0.v2, su_b, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, su_b, a1.v2);
            a2.v2 = v_f32_mac_b(b2.v2, su_b, a2.v2); a3.v2 = v_f32_mac_b(b3.v2, su_b, a3.v2);
            a0.v3 = v_f32_mac_b(b0.v3, sg_b, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, sg_b, a1.v3);
            a2.v3 = v_f32_mac_b(b2.v3, sg_b, a2.v3); a3.v3 = v_f32_mac_b(b3.v3, sg_b, a3.v3);
            a0.v4 = v_f32_mac_b(b0.v4, su_b, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, su_b, a1.v4);
            a2.v4 = v_f32_mac_b(b2.v4, su_b, a2.v4); a3.v4 = v_f32_mac_b(b3.v4, su_b, a3.v4);
        }
        {
            const int kb = KB - 1;
            int5 scg = {grp << 1, kb, e, 0, 0}, scu = {(grp << 1) + 1, kb, e, 0, 0};
            const float sg_s = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
            const float su_s = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int ks = 0; ks < 120; ks += 8) {
                Q4MU4_SUB4(pa0, pa1, pa2, pa3, 1, 1);
                Q4MU4_SUB4(pb0, pb1, pb2, pb3, 1, 1);
            }
            Q4MU4_SUB4(pa0, pa1, pa2, pa3, 1, 0);
            Q4MU4_SUB4(pb0, pb1, pb2, pb3, 0, 0);
            const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
            a0.v1 = v_f32_mac_b(b0.v1, sg_b, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, sg_b, a1.v1);
            a2.v1 = v_f32_mac_b(b2.v1, sg_b, a2.v1); a3.v1 = v_f32_mac_b(b3.v1, sg_b, a3.v1);
            a0.v2 = v_f32_mac_b(b0.v2, su_b, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, su_b, a1.v2);
            a2.v2 = v_f32_mac_b(b2.v2, su_b, a2.v2); a3.v2 = v_f32_mac_b(b3.v2, su_b, a3.v2);
            a0.v3 = v_f32_mac_b(b0.v3, sg_b, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, sg_b, a1.v3);
            a2.v3 = v_f32_mac_b(b2.v3, sg_b, a2.v3); a3.v3 = v_f32_mac_b(b3.v3, sg_b, a3.v3);
            a0.v4 = v_f32_mac_b(b0.v4, su_b, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, su_b, a1.v4);
            a2.v4 = v_f32_mac_b(b2.v4, su_b, a2.v4); a3.v4 = v_f32_mac_b(b3.v4, su_b, a3.v4);
        }

        int5 s0 = {0, ts0, 0, 0, 0}, s1 = {0, ts1, 0, 0, 0}, s2 = {0, ts2, 0, 0, 0}, s3 = {0, ts3, 0, 0, 0};
        Q4MU4_EMIT(a0, v_f32_ld_g((__global__ float*)gen_addr(s0, x_sc)), grp, js0, ts0);
        Q4MU4_EMIT(a1, v_f32_ld_g((__global__ float*)gen_addr(s1, x_sc)), grp, js1, ts1);
        Q4MU4_EMIT(a2, v_f32_ld_g((__global__ float*)gen_addr(s2, x_sc)), grp, js2, ts2);
        if (cnt > 3) {
            Q4MU4_EMIT(a3, v_f32_ld_g((__global__ float*)gen_addr(s3, x_sc)), grp, js3, ts3);
        }
    }
}
