// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Dedicated Ultra-Tiny T=1 Native [128,128]-Block FP8 MoE Down Projection (V13 M1_P4 + 4-Acc M1_S4!).
// ALL 24 TPCs (1 wave, 3 TPCs/expert, GS=3/3/2 over NG=8):
//   - All 24 TPCs run 2-group 16-weight M1_P4 on (grp0, grp0+1) (0 RAW stalls!).
//   - sub==0/1 (has3) follow with 4-accumulator (b0..b3) 8-weight M1_S4 on (grp0+2) (0 RAW stalls, ~1.05 b/mac vs V12 1.91!).
// Index space: [24] (24 TPCs). Params: none.

#define Q4MD1_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float            q4md1_as[4];
volatile __local__ float64 q4md1_wraw;
volatile __local__ float64 q4md1_vlm[8];

static inline minifloat q4md1_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4md1_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4MD1_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4MD1_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4MD1_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4MD1_ALL_DG, wsv);
}

static inline unsigned int q4md1_mk_mask(int lane16) {
    return (unsigned int)((lane16 & 7) | ((lane16 & 8) << 2) | 0x80) * 0x01010101u;
}

static inline float64 q4md1_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

#define Q4MD1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                    \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4md1_b2f8((PV));                                                    \
        const minifloat _x1 = q4md1_b2f8((PV) >> 8);                                               \
        const minifloat _x2 = q4md1_b2f8((PV) >> 16);                                              \
        const minifloat _x3 = q4md1_b2f8((PV) >> 24);                                              \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD1_S4_4A(WA, WB, WC, WD, PV, DO_W) do {                                                 \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        const minifloat _x0 = q4md1_b2f8((PV));                                                    \
        const minifloat _x1 = q4md1_b2f8((PV) >> 8);                                               \
        const minifloat _x2 = q4md1_b2f8((PV) >> 16);                                              \
        const minifloat _x3 = q4md1_b2f8((PV) >> 24);                                              \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((WC), _x2, b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((WD), _x3, b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor u_exp, tensor w2_q, tensor w2_s, tensor ys)
{
    const int tid  = get_index_space_offset()[0];
    const int u    = (tid * 11) >> 5;
    const int sub  = tid - (u + (u << 1));
    const int grp0 = (sub == 0) ? 0 : ((sub == 1) ? 3 : 6);
    const int has3 = (sub != 2);

    int5 uc = {u, 0, 0, 0, 0};
    const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
    if (e < 0) return;

    int5 sf0 = {0, e, 0, 0, 0};
    const float64 w2s_in = v_f32_ld_tnsr_b(sf0, w2_s, SW_L0CS);

    {
        int5 sc = {0, u, 0, 0, 0};
        __global__ float* ap = (__global__ float*)gen_addr(sc, act_sc);
        q4md1_as[0] = s_f32_ld_g_inc(&ap);
        q4md1_as[1] = s_f32_ld_g_inc(&ap);
        q4md1_as[2] = s_f32_ld_g_inc(&ap);
        q4md1_as[3] = s_f32_ld_g_inc(&ap);
        #pragma loop_unroll(4)
        for (int kb = 0; kb < 4; ++kb) {
            int5 pc = {0, kb, u, 0, 0};
            prefetch((__global__ void*)gen_addr(pc, act_f8));
        }
    }

    // Pass 1 (all 24 TPCs): 2-group 16-weight M1_P4 on (grp0, grp0+1)
    {
        const int n0 = grp0 << 8, n1 = (grp0 + 1) << 8;
        const unsigned int m00 = q4md1_mk_mask((grp0 << 1) + 0);
        const unsigned int m01 = q4md1_mk_mask((grp0 << 1) + 1);
        const unsigned int m10 = q4md1_mk_mask((grp0 << 1) + 2);
        const unsigned int m11 = q4md1_mk_mask((grp0 << 1) + 3);
        int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
        int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
        minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
        minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
        wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
        uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
        minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
        minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
        {
            const float64 z = (float64)0.0f;
            #pragma loop_unroll(8)
            for (int i = 0; i < 8; ++i) q4md1_vlm[i] = z;
        }
        #pragma loop_unroll(1)
        for (int kb = 0; kb < 4; ++kb) {
            const int last_kb = (kb == 3);
            int5 xc = {0, kb, u, 0, 0};
            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
            unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 7; ++s) {
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
            }
            if (!last_kb) {
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
            } else {
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                Q4MD1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                Q4MD1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
            }
            if (kb == 0) q4md1_wraw = w2s_in;
            const float64 r_dg = q4md1_bcast_dg((kb == 0) ? w2s_in : q4md1_wraw, kb);
            const float64 as0 = (float64)q4md1_as[kb];
            const float64 s00 = q4md1_shuf16(r_dg, m00) * as0, s01 = q4md1_shuf16(r_dg, m01) * as0;
            const float64 s10 = q4md1_shuf16(r_dg, m10) * as0, s11 = q4md1_shuf16(r_dg, m11) * as0;
            float64 t0 = q4md1_vlm[0], t1 = q4md1_vlm[1], t2 = q4md1_vlm[2], t3 = q4md1_vlm[3];
            q4md1_vlm[0] = v_f32_mac_b(b0.v1 + b1.v1, s00, t0); q4md1_vlm[1] = v_f32_mac_b(b0.v3 + b1.v3, s00, t1);
            q4md1_vlm[2] = v_f32_mac_b(b0.v2 + b1.v2, s01, t2); q4md1_vlm[3] = v_f32_mac_b(b0.v4 + b1.v4, s01, t3);
            t0 = q4md1_vlm[4]; t1 = q4md1_vlm[5]; t2 = q4md1_vlm[6]; t3 = q4md1_vlm[7];
            q4md1_vlm[4] = v_f32_mac_b(c0.v1 + c1.v1, s10, t0); q4md1_vlm[5] = v_f32_mac_b(c0.v3 + c1.v3, s10, t1);
            q4md1_vlm[6] = v_f32_mac_b(c0.v2 + c1.v2, s11, t2); q4md1_vlm[7] = v_f32_mac_b(c0.v4 + c1.v4, s11, t3);
        }
        int5 oc0 = {n0, u, 0, 0, 0};
        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[0], q4md1_vlm[1]}));
        oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[2], q4md1_vlm[3]}));
        oc0[0] = n1;       v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[4], q4md1_vlm[5]}));
        oc0[0] = n1 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[6], q4md1_vlm[7]}));
    }

    // Pass 2 (sub==0/1): 1-group 4-accumulator (b0..b3 = 0 RAW stalls!) 8-weight M1_S4_4A on (grp0+2)
    if (has3) {
        const int g2 = grp0 + 2;
        const int n2 = g2 << 8;
        const unsigned int m20 = q4md1_mk_mask((g2 << 1) + 0);
        const unsigned int m21 = q4md1_mk_mask((g2 << 1) + 1);
        int5 wc0 = {n2, 0, e, 0, 0}, wc1 = {n2, 1, e, 0, 0}, wc2 = {n2, 2, e, 0, 0}, wc3 = {n2, 3, e, 0, 0};
        minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
        minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
        wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
        {
            const float64 z = (float64)0.0f;
            q4md1_vlm[0] = z; q4md1_vlm[1] = z; q4md1_vlm[2] = z; q4md1_vlm[3] = z;
        }
        #pragma loop_unroll(1)
        for (int kb = 0; kb < 4; ++kb) {
            const int last_kb = (kb == 3);
            int5 xc = {0, kb, u, 0, 0};
            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
            unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 7; ++s) {
                Q4MD1_S4_4A(w0, w1, w2, w3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                Q4MD1_S4_4A(w4, w5, w6, w7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                Q4MD1_S4_4A(w0, w1, w2, w3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                Q4MD1_S4_4A(w4, w5, w6, w7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
            }
            if (!last_kb) {
                Q4MD1_S4_4A(w0, w1, w2, w3, p0, 1);
                Q4MD1_S4_4A(w4, w5, w6, w7, p1, 1);
                Q4MD1_S4_4A(w0, w1, w2, w3, p2, 1);
                Q4MD1_S4_4A(w4, w5, w6, w7, p3, 1);
            } else {
                Q4MD1_S4_4A(w0, w1, w2, w3, p0, 1);
                Q4MD1_S4_4A(w4, w5, w6, w7, p1, 1);
                Q4MD1_S4_4A(w0, w1, w2, w3, p2, 0);
                Q4MD1_S4_4A(w4, w5, w6, w7, p3, 0);
            }
            const float64 r_dg = q4md1_bcast_dg(q4md1_wraw, kb);
            const float64 as0 = (float64)q4md1_as[kb];
            const float64 s20 = q4md1_shuf16(r_dg, m20) * as0, s21 = q4md1_shuf16(r_dg, m21) * as0;
            float64 t0 = q4md1_vlm[0], t1 = q4md1_vlm[1], t2 = q4md1_vlm[2], t3 = q4md1_vlm[3];
            q4md1_vlm[0] = v_f32_mac_b((b0.v1 + b1.v1) + (b2.v1 + b3.v1), s20, t0);
            q4md1_vlm[1] = v_f32_mac_b((b0.v3 + b1.v3) + (b2.v3 + b3.v3), s20, t1);
            q4md1_vlm[2] = v_f32_mac_b((b0.v2 + b1.v2) + (b2.v2 + b3.v2), s21, t2);
            q4md1_vlm[3] = v_f32_mac_b((b0.v4 + b1.v4) + (b2.v4 + b3.v4), s21, t3);
        }
        int5 oc2 = {n2, u, 0, 0, 0};
        v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[0], q4md1_vlm[1]}));
        oc2[0] = n2 + 128;
        v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md1_vlm[2], q4md1_vlm[3]}));
    }
}
