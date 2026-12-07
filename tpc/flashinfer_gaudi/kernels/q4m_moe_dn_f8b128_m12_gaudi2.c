// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native [128,128]-Block FP8 MoE Down Projection (V12 Lean L0I + Contiguous act_sc!).
// Breakthroughs in V12:
//   1. Contiguous act_sc {4, J, V} (16B/token = 1 L0D line vs 16 strided 256B misses -> +275 GB/s on M4_P2!).
//   2. Lean Verify-only kernel (~2.2x smaller .text -> ~28 KiB, 100% L0I resident!).
//      Removes T=1, legacy !is_v8, and ALL S4 paths (GS = ((code>>16)&7 + 1)<<1 is ALWAYS even: 2, 4, 6, 8!).
//   3. 4-tile 1024B/k-step M1_Q4 (1,650-1,750 GB/s!), M1_P4, M2_P4, M3_P2, M4_P2.
//   4. Zero-stall vector w2_s [64, E] for cnt<=2; pipelined top-of-kb scalar w2_s for cnt>=3.
//   5. Volatile VLM + pre-zero + 4-wide pipelined VLM_MAC4 (zero stack spills!).
// Index space: [24] (24 TPCs). Params: none.

#define Q4MD_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ float            q4md_as[4 * 4];  // 64 B SLM: 4 tokens x 4 block scales
volatile __local__ float64 q4md_wraw;       // 256 B VLM: all 64 FP32 w2_s scales for cnt<=2
volatile __local__ float64 q4md_vlm[32];    // 8 KiB VLM: volatile stops LLVM LICM PHI-promotion & stack spills!

static inline minifloat q4md_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline float64 q4md_bcast_dg(float64 wsv, int dg) {
    if (dg == 0)      return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 0, 0, 0, 0, Q4MD_ALL_DG, wsv);
    else if (dg == 1) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 1, 1, 1, 1, Q4MD_ALL_DG, wsv);
    else if (dg == 2) return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 2, 2, 2, 2, Q4MD_ALL_DG, wsv);
    else              return v_f32_mov_dual_group_all_b(wsv, 0xffffffff, 3, 3, 3, 3, Q4MD_ALL_DG, wsv);
}

static inline unsigned int q4md_mk_mask(int lane16) {
    return (unsigned int)((lane16 & 7) | ((lane16 & 8) << 2) | 0x80) * 0x01010101u;
}

static inline float64 q4md_shuf16(float64 r_dg, unsigned int mask32) {
    const uint64 idx = (uint64)mask32;
    return v_f32_shuffle_b(r_dg, *((uchar256*)&idx), 0, r_dg);
}

// Contiguous 16B act_sc burst (ALL 4 kb scales in ONE L0D line!)
static inline void q4md_load_sc4(tensor act_sc, int js, int ts, int slot) {
    const int base = slot << 2;
    int5 sc = {0, js, ts, 0, 0};
    __global__ float* ap = (__global__ float*)gen_addr(sc, act_sc);
    q4md_as[base + 0] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 1] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 2] = s_f32_ld_g_inc(&ap);
    q4md_as[base + 3] = s_f32_ld_g_inc(&ap);
}

static inline void q4md_pf_act4(tensor act_f8, int js, int ts) {
    #pragma loop_unroll(4)
    for (int kb = 0; kb < 4; ++kb) {
        int5 pc = {0, kb, js, ts, 0};
        prefetch((__global__ void*)gen_addr(pc, act_f8));
    }
}

#define Q4MD_VLM_MAC4(BASE, B, S0, S1) do {                                                        \
        float64 _t0 = q4md_vlm[(BASE) + 0], _t1 = q4md_vlm[(BASE) + 1];                            \
        float64 _t2 = q4md_vlm[(BASE) + 2], _t3 = q4md_vlm[(BASE) + 3];                            \
        q4md_vlm[(BASE) + 0] = v_f32_mac_b((B).v1, (S0), _t0);                                     \
        q4md_vlm[(BASE) + 1] = v_f32_mac_b((B).v3, (S0), _t1);                                     \
        q4md_vlm[(BASE) + 2] = v_f32_mac_b((B).v2, (S1), _t2);                                     \
        q4md_vlm[(BASE) + 3] = v_f32_mac_b((B).v4, (S1), _t3);                                     \
    } while (0)

#define Q4MD_M1_Q4(W0, W1, W2, W3, XV, DO_W) do {                                                  \
        if (DO_W) { c0[1] += 1; c1[1] += 1; c2[1] += 1; c3[1] += 1; }                              \
        const minifloat _x = q4md_b2f8((XV));                                                      \
        b0 = v_f8_mac_acc32_b((W0), _x, b0, 0); if (DO_W) (W0) = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((W1), _x, b1, 0); if (DO_W) (W1) = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((W2), _x, b2, 0); if (DO_W) (W2) = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((W3), _x, b3, 0); if (DO_W) (W3) = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                  \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4md_b2f8((PV));                                                     \
        const minifloat _x1 = q4md_b2f8((PV) >> 8);                                                \
        const minifloat _x2 = q4md_b2f8((PV) >> 16);                                               \
        const minifloat _x3 = q4md_b2f8((PV) >> 24);                                               \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), _x1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UB), _x1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WD), _x3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c1 = v_f8_mac_acc32_b((UD), _x3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = q4md_b2f8((PA)),       _b0 = q4md_b2f8((PB));                        \
        const minifloat _a1 = q4md_b2f8((PA) >> 8),  _b1 = q4md_b2f8((PB) >> 8);                   \
        const minifloat _a2 = q4md_b2f8((PA) >> 16), _b2 = q4md_b2f8((PB) >> 16);                  \
        const minifloat _a3 = q4md_b2f8((PA) >> 24), _b3 = q4md_b2f8((PB) >> 24);                  \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M3_P2(P0, P1, P2, DO_W) do {                                                          \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4md_b2f8((P0)),       _x10 = q4md_b2f8((P1)),       _x20 = q4md_b2f8((P2));       \
        const minifloat _x01 = q4md_b2f8((P0) >> 8),  _x11 = q4md_b2f8((P1) >> 8),  _x21 = q4md_b2f8((P2) >> 8);  \
        const minifloat _x02 = q4md_b2f8((P0) >> 16), _x12 = q4md_b2f8((P1) >> 16), _x22 = q4md_b2f8((P2) >> 16); \
        const minifloat _x03 = q4md_b2f8((P0) >> 24), _x13 = q4md_b2f8((P1) >> 24), _x23 = q4md_b2f8((P2) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0); b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0); c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0); b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0); c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0); b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0); c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0); b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0); c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M4_P2(P0, P1, P2, P3, DO_W) do {                                                      \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4md_b2f8((P0)),       _x10 = q4md_b2f8((P1)),       _x20 = q4md_b2f8((P2)),       _x30 = q4md_b2f8((P3));       \
        const minifloat _x01 = q4md_b2f8((P0) >> 8),  _x11 = q4md_b2f8((P1) >> 8),  _x21 = q4md_b2f8((P2) >> 8),  _x31 = q4md_b2f8((P3) >> 8);  \
        const minifloat _x02 = q4md_b2f8((P0) >> 16), _x12 = q4md_b2f8((P1) >> 16), _x22 = q4md_b2f8((P2) >> 16), _x32 = q4md_b2f8((P3) >> 16); \
        const minifloat _x03 = q4md_b2f8((P0) >> 24), _x13 = q4md_b2f8((P1) >> 24), _x23 = q4md_b2f8((P2) >> 24), _x33 = q4md_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b(w0, _x00, b0, 0); b1 = v_f8_mac_acc32_b(w0, _x10, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w0, _x20, b2, 0); b3 = v_f8_mac_acc32_b(w0, _x30, b3, 0); if (DO_W) w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u0, _x00, c0, 0); c1 = v_f8_mac_acc32_b(u0, _x10, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u0, _x20, c2, 0); c3 = v_f8_mac_acc32_b(u0, _x30, c3, 0); if (DO_W) u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w1, _x01, b0, 0); b1 = v_f8_mac_acc32_b(w1, _x11, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w1, _x21, b2, 0); b3 = v_f8_mac_acc32_b(w1, _x31, b3, 0); if (DO_W) w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u1, _x01, c0, 0); c1 = v_f8_mac_acc32_b(u1, _x11, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u1, _x21, c2, 0); c3 = v_f8_mac_acc32_b(u1, _x31, c3, 0); if (DO_W) u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w2, _x02, b0, 0); b1 = v_f8_mac_acc32_b(w2, _x12, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w2, _x22, b2, 0); b3 = v_f8_mac_acc32_b(w2, _x32, b3, 0); if (DO_W) w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u2, _x02, c0, 0); c1 = v_f8_mac_acc32_b(u2, _x12, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u2, _x22, c2, 0); c3 = v_f8_mac_acc32_b(u2, _x32, c3, 0); if (DO_W) u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b(w3, _x03, b0, 0); b1 = v_f8_mac_acc32_b(w3, _x13, b1, 0);            \
        b2 = v_f8_mac_acc32_b(w3, _x23, b2, 0); b3 = v_f8_mac_acc32_b(w3, _x33, b3, 0); if (DO_W) w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b(u3, _x03, c0, 0); c1 = v_f8_mac_acc32_b(u3, _x13, c1, 0);            \
        c2 = v_f8_mac_acc32_b(u3, _x23, c2, 0); c3 = v_f8_mac_acc32_b(u3, _x33, c3, 0); if (DO_W) u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor u_m1, tensor u_m2, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w2_q, tensor w2_s, tensor ys)
{
    (void)u_m2; (void)u_slot;
    const int tid   = get_index_space_offset()[0];
    const int KB    = get_dim_size(w2_q, 1) >> 7;  // 4
    const int MAX_Q = get_dim_size(u_m1, 0) - 1;

    int5 nc = {MAX_Q, tid, 0, 0, 0};
    const int NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m1));

    #pragma loop_unroll(1)
    for (int qi = 0; qi < NT; ++qi) {
        int5 qc = {qi, tid, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m1));
        const int cnt  = (code & 3) + 1;
        const int k0   = (code >> 2) & 15;
        const int u    = (code >> 6) & 127;
        const int grp0 = ((code >> 13) & 7) << 1;      // NG=8 = 2 * NG_up(4)
        const int GS   = (((code >> 16) & 7) + 1) << 1; // ALWAYS even: 2, 4, 6, or 8!

        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        if (cnt == 1) {
            int5 sf0 = {0, e, 0, 0, 0};
            const float64 w2s_in = v_f32_ld_tnsr_b(sf0, w2_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_pf_act4(act_f8, js0, ts0);
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; ) {
                const int grp = grp0 + g, n0 = grp << 8;
                if (g + 3 < GS) {
                    int5 c0 = {n0, 0, e, 0, 0}, c1 = {n0 + 256, 0, e, 0, 0}, c2 = {n0 + 512, 0, e, 0, 0}, c3 = {n0 + 768, 0, e, 0, 0};
                    minifloat256 w0a = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1a = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2a = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3a = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 1; c1[1] = 1; c2[1] = 1; c3[1] = 1;
                    minifloat256 w0b = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1b = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2b = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3b = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 2; c1[1] = 2; c2[1] = 2; c3[1] = 2;
                    minifloat256 w0c = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1c = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2c = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3c = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    c0[1] = 3; c1[1] = 3; c2[1] = 3; c3[1] = 3;
                    minifloat256 w0d = v_f8_ld_tnsr_b(c0, w2_q, SW_L0CS), w1d = v_f8_ld_tnsr_b(c1, w2_q, SW_L0CS);
                    minifloat256 w2d = v_f8_ld_tnsr_b(c2, w2_q, SW_L0CS), w3d = v_f8_ld_tnsr_b(c3, w2_q, SW_L0CS);
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(16)
                        for (int i = 0; i < 16; ++i) q4md_vlm[i] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 xc = {0, kb, js0, ts0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1); p1 = s_u32_ld_g_inc(&xp);
                        }
                        Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p0,       1);
                        Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p0 >> 8,  1);
                        Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p0 >> 16, 1);
                        Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p0 >> 24, 1);
                        if (!last_kb) {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       1);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  1);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 1);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 1);
                        } else {
                            Q4MD_M1_Q4(w0a, w1a, w2a, w3a, p1,       0);
                            Q4MD_M1_Q4(w0b, w1b, w2b, w3b, p1 >> 8,  0);
                            Q4MD_M1_Q4(w0c, w1c, w2c, w3c, p1 >> 16, 0);
                            Q4MD_M1_Q4(w0d, w1d, w2d, w3d, p1 >> 24, 0);
                        }
                        if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                        const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                        const float64 as0 = (float64)q4md_as[kb];
                        const int gb = grp << 1;
                        const float64 s0 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 0)) * as0, s1 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 1)) * as0;
                        Q4MD_VLM_MAC4(0,  b0, s0, s1);
                        const float64 s2 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 2)) * as0, s3 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 3)) * as0;
                        Q4MD_VLM_MAC4(4,  b1, s2, s3);
                        const float64 s4 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 4)) * as0, s5 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 5)) * as0;
                        Q4MD_VLM_MAC4(8,  b2, s4, s5);
                        const float64 s6 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 6)) * as0, s7 = q4md_shuf16(r_dg, q4md_mk_mask(gb + 7)) * as0;
                        Q4MD_VLM_MAC4(12, b3, s6, s7);
                    }
                    int5 oc0 = {n0, js0, ts0, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                    oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                    oc0[0] = n0 + 256; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4],  q4md_vlm[5]}));
                    oc0[0] = n0 + 384; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6],  q4md_vlm[7]}));
                    oc0[0] = n0 + 512; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[8],  q4md_vlm[9]}));
                    oc0[0] = n0 + 640; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[10], q4md_vlm[11]}));
                    oc0[0] = n0 + 768; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[12], q4md_vlm[13]}));
                    oc0[0] = n0 + 896; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[14], q4md_vlm[15]}));
                    g += 4;
                } else {
                    const int n1 = (grp + 1) << 8;
                    const unsigned int m00 = q4md_mk_mask((grp << 1) + 0), m01 = q4md_mk_mask((grp << 1) + 1);
                    const unsigned int m10 = q4md_mk_mask((grp << 1) + 2), m11 = q4md_mk_mask((grp << 1) + 3);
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
                        q4md_vlm[0]  = z; q4md_vlm[1]  = z; q4md_vlm[2]  = z; q4md_vlm[3]  = z;
                        q4md_vlm[16] = z; q4md_vlm[17] = z; q4md_vlm[18] = z; q4md_vlm[19] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 xc = {0, kb, js0, ts0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
                        } else {
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MD_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                            Q4MD_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                        }
                        if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                        const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                        const float64 as0 = (float64)q4md_as[kb];
                        const float64 s00 = q4md_shuf16(r_dg, m00) * as0, s01 = q4md_shuf16(r_dg, m01) * as0;
                        const float64 s10 = q4md_shuf16(r_dg, m10) * as0, s11 = q4md_shuf16(r_dg, m11) * as0;
                        float64 t0 = q4md_vlm[0], t1 = q4md_vlm[1], t2 = q4md_vlm[2], t3 = q4md_vlm[3];
                        q4md_vlm[0]  = v_f32_mac_b(b0.v1 + b1.v1, s00, t0); q4md_vlm[1]  = v_f32_mac_b(b0.v3 + b1.v3, s00, t1);
                        q4md_vlm[2]  = v_f32_mac_b(b0.v2 + b1.v2, s01, t2); q4md_vlm[3]  = v_f32_mac_b(b0.v4 + b1.v4, s01, t3);
                        t0 = q4md_vlm[16]; t1 = q4md_vlm[17]; t2 = q4md_vlm[18]; t3 = q4md_vlm[19];
                        q4md_vlm[16] = v_f32_mac_b(c0.v1 + c1.v1, s10, t0); q4md_vlm[17] = v_f32_mac_b(c0.v3 + c1.v3, s10, t1);
                        q4md_vlm[18] = v_f32_mac_b(c0.v2 + c1.v2, s11, t2); q4md_vlm[19] = v_f32_mac_b(c0.v4 + c1.v4, s11, t3);
                    }
                    int5 oc0 = {n0, js0, ts0, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                    oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                    oc0[0] = n1;       v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                    oc0[0] = n1 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                    g += 2;
                }
            }
        } else if (cnt == 2) {
            int5 sf0 = {0, e, 0, 0, 0};
            const float64 w2s_in = v_f32_ld_tnsr_b(sf0, w2_s, SW_L0CS);
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_load_sc4(act_sc, js1, ts1, 1);
            q4md_pf_act4(act_f8, js0, ts0);
            q4md_pf_act4(act_f8, js1, ts1);
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; g += 2) {
                const int grp = grp0 + g, n0 = grp << 8, n1 = (grp + 1) << 8;
                const unsigned int m00 = q4md_mk_mask((grp << 1) + 0), m01 = q4md_mk_mask((grp << 1) + 1);
                const unsigned int m10 = q4md_mk_mask((grp << 1) + 2), m11 = q4md_mk_mask((grp << 1) + 3);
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
                    for (int i = 0; i < 8; ++i) { q4md_vlm[i] = z; q4md_vlm[16 + i] = z; }
                }
                #pragma loop_unroll(1)
                for (int kb = 0; kb < KB; ++kb) {
                    const int last_kb = (kb == KB - 1);
                    float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                    int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                    unsigned int a0_p = s_u32_ld_g_inc(&xp0), b0_p = s_u32_ld_g_inc(&xp1);
                    unsigned int a1_p = s_u32_ld_g_inc(&xp0), b1_p = s_u32_ld_g_inc(&xp1);
                    #pragma loop_unroll(1)
                    for (int s = 0; s < 15; ++s) {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                        a0_p = s_u32_ld_g_inc(&xp0); b0_p = s_u32_ld_g_inc(&xp1);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                        a1_p = s_u32_ld_g_inc(&xp0); b1_p = s_u32_ld_g_inc(&xp1);
                    }
                    if (!last_kb) {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                    } else {
                        Q4MD_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 0);
                        Q4MD_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 0);
                    }
                    if (g == 0 && kb == 0) q4md_wraw = w2s_in;
                    const float64 r_dg = q4md_bcast_dg((g == 0 && kb == 0) ? w2s_in : q4md_wraw, kb);
                    const float64 as0 = (float64)q4md_as[kb], as1 = (float64)q4md_as[4 + kb];
                    const float64 ws0 = q4md_shuf16(r_dg, m00), ws1 = q4md_shuf16(r_dg, m01);
                    const float64 wd0 = q4md_shuf16(r_dg, m10), wd1 = q4md_shuf16(r_dg, m11);
                    Q4MD_VLM_MAC4(0,  b0, ws0 * as0, ws1 * as0); Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1);
                    Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1);
                }
                int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0};
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0],  q4md_vlm[1]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4],  q4md_vlm[5]}));
                oc0[0] = n0 + 128; oc1[0] = n0 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2],  q4md_vlm[3]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6],  q4md_vlm[7]}));
                oc0[0] = n1; oc1[0] = n1;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[20], q4md_vlm[21]}));
                oc0[0] = n1 + 128; oc1[0] = n1 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[22], q4md_vlm[23]}));
            }
        } else {
            // cnt == 3 or 4: Contiguous 16B act_sc burst + act_f8 prefetch + 2-deep 16-weight HBM prefetch!
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0}, tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
            const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
            const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
            const int ts0 = pk0 & 255, js0 = pk0 >> 8, ts1 = pk1 & 255, js1 = pk1 >> 8;
            const int ts2 = pk2 & 255, js2 = pk2 >> 8, ts3 = pk3 & 255, js3 = pk3 >> 8;
            q4md_load_sc4(act_sc, js0, ts0, 0);
            q4md_load_sc4(act_sc, js1, ts1, 1);
            q4md_load_sc4(act_sc, js2, ts2, 2);
            if (cnt == 4) q4md_load_sc4(act_sc, js3, ts3, 3);
            q4md_pf_act4(act_f8, js0, ts0);
            q4md_pf_act4(act_f8, js1, ts1);
            q4md_pf_act4(act_f8, js2, ts2);
            if (cnt == 4) q4md_pf_act4(act_f8, js3, ts3);
            int5 ps0 = {0, e, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(ps0, w2_s));
            #pragma loop_unroll(1)
            for (int g = 0; g < GS; g += 2) {
                const int grp = grp0 + g, n0 = grp << 8, n1 = (grp + 1) << 8;
                int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                if (cnt == 3) {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(12)
                        for (int i = 0; i < 12; ++i) { q4md_vlm[i] = z; q4md_vlm[16 + i] = z; }
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 sc = {(kb << 4) + (grp << 1), e, 0, 0, 0};
                        __global__ float* sp = (__global__ float*)gen_addr(sc, w2_s);
                        const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                        const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0};
                        int5 x0 = {0, kb, js0, ts0, 0}, x1 = {0, kb, js1, ts1, 0}, x2 = {0, kb, js2, ts2, 0};
                        __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(x0, act_f8);
                        __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(x1, act_f8);
                        __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(x2, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 31; ++s) {
                            Q4MD_M3_P2(p0, p1, p2, 1);
                            p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p);
                        }
                        if (!last_kb) {
                            Q4MD_M3_P2(p0, p1, p2, 1);
                        } else {
                            Q4MD_M3_P2(p0, p1, p2, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb];
                        Q4MD_VLM_MAC4(0,  b0, ws0 * as0, ws1 * as0); Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1); Q4MD_VLM_MAC4(8,  b2, ws0 * as2, ws1 * as2);
                        Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1); Q4MD_VLM_MAC4(24, c2, wd0 * as2, wd1 * as2);
                    }
                } else {
                    {
                        const float64 z = (float64)0.0f;
                        #pragma loop_unroll(8)
                        for (int i = 0; i < 32; ++i) q4md_vlm[i] = z;
                    }
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        int5 sc = {(kb << 4) + (grp << 1), e, 0, 0, 0};
                        __global__ float* sp = (__global__ float*)gen_addr(sc, w2_s);
                        const float ws0 = s_f32_ld_g_inc(&sp), ws1 = s_f32_ld_g_inc(&sp);
                        const float wd0 = s_f32_ld_g_inc(&sp), wd1 = s_f32_ld_g_inc(&sp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                        int5 x0 = {0, kb, js0, ts0, 0}, x1 = {0, kb, js1, ts1, 0}, x2 = {0, kb, js2, ts2, 0}, x3 = {0, kb, js3, ts3, 0};
                        __global__ unsigned int* p0p = (__global__ unsigned int*)gen_addr(x0, act_f8);
                        __global__ unsigned int* p1p = (__global__ unsigned int*)gen_addr(x1, act_f8);
                        __global__ unsigned int* p2p = (__global__ unsigned int*)gen_addr(x2, act_f8);
                        __global__ unsigned int* p3p = (__global__ unsigned int*)gen_addr(x3, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&p0p), p1 = s_u32_ld_g_inc(&p1p), p2 = s_u32_ld_g_inc(&p2p), p3 = s_u32_ld_g_inc(&p3p);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 31; ++s) {
                            Q4MD_M4_P2(p0, p1, p2, p3, 1);
                            p0 = s_u32_ld_g_inc(&p0p); p1 = s_u32_ld_g_inc(&p1p); p2 = s_u32_ld_g_inc(&p2p); p3 = s_u32_ld_g_inc(&p3p);
                        }
                        if (!last_kb) {
                            Q4MD_M4_P2(p0, p1, p2, p3, 1);
                        } else {
                            Q4MD_M4_P2(p0, p1, p2, p3, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb], as3 = q4md_as[12 + kb];
                        q4md_vlm[0] = v_f32_mac_b(b0.v1, ws0 * as0, q4md_vlm[0]);
                        q4md_vlm[1] = v_f32_mac_b(b0.v3, ws0 * as0, q4md_vlm[1]);
                        float64 _z2 = q4md_vlm[2], _z3 = q4md_vlm[3];
                        q4md_vlm[2] = v_f32_mac_b(b0.v2, ws1 * as0, _z2); q4md_vlm[3] = v_f32_mac_b(b0.v4, ws1 * as0, _z3);
                        Q4MD_VLM_MAC4(4,  b1, ws0 * as1, ws1 * as1); Q4MD_VLM_MAC4(8,  b2, ws0 * as2, ws1 * as2); Q4MD_VLM_MAC4(12, b3, ws0 * as3, ws1 * as3);
                        Q4MD_VLM_MAC4(16, c0, wd0 * as0, wd1 * as0); Q4MD_VLM_MAC4(20, c1, wd0 * as1, wd1 * as1);
                        Q4MD_VLM_MAC4(24, c2, wd0 * as2, wd1 * as2); Q4MD_VLM_MAC4(28, c3, wd0 * as3, wd1 * as3);
                    }
                }
                int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0}, oc2 = {n0, js2, ts2, 0, 0};
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[0], q4md_vlm[1]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[4], q4md_vlm[5]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[8], q4md_vlm[9]}));
                oc0[0] = n0 + 128; oc1[0] = n0 + 128; oc2[0] = n0 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[2], q4md_vlm[3]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[6], q4md_vlm[7]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[10], q4md_vlm[11]}));
                oc0[0] = n1; oc1[0] = n1; oc2[0] = n1;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[16], q4md_vlm[17]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[20], q4md_vlm[21]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[24], q4md_vlm[25]}));
                oc0[0] = n1 + 128; oc1[0] = n1 + 128; oc2[0] = n1 + 128;
                v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[18], q4md_vlm[19]}));
                v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[22], q4md_vlm[23]}));
                v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[26], q4md_vlm[27]}));
                if (cnt == 4) {
                    int5 oc3 = {n0, js3, ts3, 0, 0};
                    v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[12], q4md_vlm[13]}));
                    oc3[0] = n0 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[14], q4md_vlm[15]}));
                    oc3[0] = n1;       v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[28], q4md_vlm[29]}));
                    oc3[0] = n1 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4md_vlm[30], q4md_vlm[31]}));
                }
            }
        }
    }
}
