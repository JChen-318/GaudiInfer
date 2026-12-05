// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native [128,128]-Block FP8 MoE Down Projection (m4 queue: cnt == 3 or 4, V3!).
// 2-deep scalar act prefetch (pa/pb = 8 k-steps = ~36 cyc ahead -> ZERO ld_g stall!) + 4-deep w0..w3 + ZERO branches!
// Index space: [24] (24 TPCs). Params: none.

static inline minifloat q4md4_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

#define Q4MD4_SUB4(P0, P1, P2, P3, DO_W, DO_X) do {                                                \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b(w0, q4md4_b2f8((P0)), b0, 0);                                        \
        b1 = v_f8_mac_acc32_b(w0, q4md4_b2f8((P1)), b1, 0);                                        \
        b2 = v_f8_mac_acc32_b(w0, q4md4_b2f8((P2)), b2, 0);                                        \
        b3 = v_f8_mac_acc32_b(w0, q4md4_b2f8((P3)), b3, 0);                                        \
        if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS);                                         \
        b0 = v_f8_mac_acc32_b(w1, q4md4_b2f8((P0) >> 8), b0, 0);                                   \
        b1 = v_f8_mac_acc32_b(w1, q4md4_b2f8((P1) >> 8), b1, 0);                                   \
        b2 = v_f8_mac_acc32_b(w1, q4md4_b2f8((P2) >> 8), b2, 0);                                   \
        b3 = v_f8_mac_acc32_b(w1, q4md4_b2f8((P3) >> 8), b3, 0);                                   \
        if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);                                         \
        b0 = v_f8_mac_acc32_b(w2, q4md4_b2f8((P0) >> 16), b0, 0);                                  \
        b1 = v_f8_mac_acc32_b(w2, q4md4_b2f8((P1) >> 16), b1, 0);                                  \
        b2 = v_f8_mac_acc32_b(w2, q4md4_b2f8((P2) >> 16), b2, 0);                                  \
        b3 = v_f8_mac_acc32_b(w2, q4md4_b2f8((P3) >> 16), b3, 0);                                  \
        if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS);                                         \
        b0 = v_f8_mac_acc32_b(w3, q4md4_b2f8((P0) >> 24), b0, 0);                                  \
        b1 = v_f8_mac_acc32_b(w3, q4md4_b2f8((P1) >> 24), b1, 0);                                  \
        b2 = v_f8_mac_acc32_b(w3, q4md4_b2f8((P2) >> 24), b2, 0);                                  \
        b3 = v_f8_mac_acc32_b(w3, q4md4_b2f8((P3) >> 24), b3, 0);                                  \
        if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);                                         \
        if (DO_X) {                                                                                \
            xc0[0] += 4; xc1[0] += 4; xc2[0] += 4; xc3[0] += 4;                                    \
            (P0) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, act_f8));                    \
            (P1) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, act_f8));                    \
            (P2) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, act_f8));                    \
            (P3) = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, act_f8));                    \
        }                                                                                          \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor u_m4, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w2_q, tensor w2_s, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(w2_q, 1);    // 512
    const int KB     = K >> 7;                   // 4
    const int NG     = get_dim_size(w2_q, 0) >> 8; // 8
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
        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS);
        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS);
        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);

        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int kb = 0; kb < KB - 1; ++kb) {
            int5 sc0 = {grp << 1, kb, e, 0, 0}, sc1 = {(grp << 1) + 1, kb, e, 0, 0};
            const float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
            const float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
            int5 ac0 = {0, kb, js0, ts0, 0}, ac1 = {0, kb, js1, ts1, 0};
            int5 ac2 = {0, kb, js2, ts2, 0}, ac3 = {0, kb, js3, ts3, 0};
            const float as0 = s_f32_ld_g((__global__ float*)gen_addr(ac0, act_sc));
            const float as1 = s_f32_ld_g((__global__ float*)gen_addr(ac1, act_sc));
            const float as2 = s_f32_ld_g((__global__ float*)gen_addr(ac2, act_sc));
            const float as3 = s_f32_ld_g((__global__ float*)gen_addr(ac3, act_sc));

            int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
            int5 xc2 = {0, kb, js2, ts2, 0}, xc3 = {0, kb, js3, ts3, 0};
            unsigned int pa0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, act_f8));
            unsigned int pa1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, act_f8));
            unsigned int pa2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, act_f8));
            unsigned int pa3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, act_f8));
            xc0[0] = 4; xc1[0] = 4; xc2[0] = 4; xc3[0] = 4;
            unsigned int pb0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, act_f8));
            unsigned int pb1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, act_f8));
            unsigned int pb2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, act_f8));
            unsigned int pb3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, act_f8));

            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int ks = 0; ks < 120; ks += 8) {
                Q4MD4_SUB4(pa0, pa1, pa2, pa3, 1, 1);
                Q4MD4_SUB4(pb0, pb1, pb2, pb3, 1, 1);
            }
            Q4MD4_SUB4(pa0, pa1, pa2, pa3, 1, 0);
            Q4MD4_SUB4(pb0, pb1, pb2, pb3, 1, 0);

            const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
            const float64 s10 = (float64)(ws0 * as1), s11 = (float64)(ws1 * as1);
            const float64 s20 = (float64)(ws0 * as2), s21 = (float64)(ws1 * as2);
            const float64 s30 = (float64)(ws0 * as3), s31 = (float64)(ws1 * as3);
            a0.v1 = v_f32_mac_b(b0.v1, s00, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, s10, a1.v1);
            a2.v1 = v_f32_mac_b(b2.v1, s20, a2.v1); a3.v1 = v_f32_mac_b(b3.v1, s30, a3.v1);
            a0.v3 = v_f32_mac_b(b0.v3, s00, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, s10, a1.v3);
            a2.v3 = v_f32_mac_b(b2.v3, s20, a2.v3); a3.v3 = v_f32_mac_b(b3.v3, s30, a3.v3);
            a0.v2 = v_f32_mac_b(b0.v2, s01, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, s11, a1.v2);
            a2.v2 = v_f32_mac_b(b2.v2, s21, a2.v2); a3.v2 = v_f32_mac_b(b3.v2, s31, a3.v2);
            a0.v4 = v_f32_mac_b(b0.v4, s01, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, s11, a1.v4);
            a2.v4 = v_f32_mac_b(b2.v4, s21, a2.v4); a3.v4 = v_f32_mac_b(b3.v4, s31, a3.v4);
        }
        {
            const int kb = KB - 1;
            int5 sc0 = {grp << 1, kb, e, 0, 0}, sc1 = {(grp << 1) + 1, kb, e, 0, 0};
            const float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
            const float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
            int5 ac0 = {0, kb, js0, ts0, 0}, ac1 = {0, kb, js1, ts1, 0};
            int5 ac2 = {0, kb, js2, ts2, 0}, ac3 = {0, kb, js3, ts3, 0};
            const float as0 = s_f32_ld_g((__global__ float*)gen_addr(ac0, act_sc));
            const float as1 = s_f32_ld_g((__global__ float*)gen_addr(ac1, act_sc));
            const float as2 = s_f32_ld_g((__global__ float*)gen_addr(ac2, act_sc));
            const float as3 = s_f32_ld_g((__global__ float*)gen_addr(ac3, act_sc));

            int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
            int5 xc2 = {0, kb, js2, ts2, 0}, xc3 = {0, kb, js3, ts3, 0};
            unsigned int pa0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, act_f8));
            unsigned int pa1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, act_f8));
            unsigned int pa2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, act_f8));
            unsigned int pa3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, act_f8));
            xc0[0] = 4; xc1[0] = 4; xc2[0] = 4; xc3[0] = 4;
            unsigned int pb0 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc0, act_f8));
            unsigned int pb1 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc1, act_f8));
            unsigned int pb2 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc2, act_f8));
            unsigned int pb3 = s_u32_ld_g((__global__ unsigned int*)gen_addr(xc3, act_f8));

            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int ks = 0; ks < 120; ks += 8) {
                Q4MD4_SUB4(pa0, pa1, pa2, pa3, 1, 1);
                Q4MD4_SUB4(pb0, pb1, pb2, pb3, 1, 1);
            }
            Q4MD4_SUB4(pa0, pa1, pa2, pa3, 1, 0);
            Q4MD4_SUB4(pb0, pb1, pb2, pb3, 0, 0);

            const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
            const float64 s10 = (float64)(ws0 * as1), s11 = (float64)(ws1 * as1);
            const float64 s20 = (float64)(ws0 * as2), s21 = (float64)(ws1 * as2);
            const float64 s30 = (float64)(ws0 * as3), s31 = (float64)(ws1 * as3);
            a0.v1 = v_f32_mac_b(b0.v1, s00, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, s10, a1.v1);
            a2.v1 = v_f32_mac_b(b2.v1, s20, a2.v1); a3.v1 = v_f32_mac_b(b3.v1, s30, a3.v1);
            a0.v3 = v_f32_mac_b(b0.v3, s00, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, s10, a1.v3);
            a2.v3 = v_f32_mac_b(b2.v3, s20, a2.v3); a3.v3 = v_f32_mac_b(b3.v3, s30, a3.v3);
            a0.v2 = v_f32_mac_b(b0.v2, s01, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, s11, a1.v2);
            a2.v2 = v_f32_mac_b(b2.v2, s21, a2.v2); a3.v2 = v_f32_mac_b(b3.v2, s31, a3.v2);
            a0.v4 = v_f32_mac_b(b0.v4, s01, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, s11, a1.v4);
            a2.v4 = v_f32_mac_b(b2.v4, s21, a2.v4); a3.v4 = v_f32_mac_b(b3.v4, s31, a3.v4);
        }

        #define Q4MD4_ST(ACC, JS, TS) do {                                                        \
            float64_pair_t ra_ = {(ACC).v1, (ACC).v3}, rb_ = {(ACC).v2, (ACC).v4};                \
            int5 oc_ = {n0, (JS), (TS), 0, 0};                                                    \
            v_bf16_st_tnsr(oc_, ys, v_convert_f32_to_bf16_all_b(ra_));                            \
            oc_[0] = n0 + 128;                                                                    \
            v_bf16_st_tnsr(oc_, ys, v_convert_f32_to_bf16_all_b(rb_));                             \
        } while (0)
        Q4MD4_ST(a0, js0, ts0);
        Q4MD4_ST(a1, js1, ts1);
        Q4MD4_ST(a2, js2, ts2);
        if (cnt > 3) {
            Q4MD4_ST(a3, js3, ts3);
        }
        #undef Q4MD4_ST
    }
}
