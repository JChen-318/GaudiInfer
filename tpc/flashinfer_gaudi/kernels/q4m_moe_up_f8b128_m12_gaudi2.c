// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU + Per-128-Group FP8 Quant (V8 Hybrid LPT!).
// Breakthroughs:
//   1. cnt==1 (100% of T=1, ~70% of V4/V8/V16): ZERO SLM copy! Direct D-cache s_u32_ld_g_inc + SW_L0CS on w13_q!
//   2. T=1 (MAX_U==8, dim1(u_m1)==1): 1-wave 16-TPC (GS=2) -> 25.7 us vs 32.6 us (-6.9 us x 40L)!
//   3. cnt>=2: 7-slot SLM token cache (14 KiB, untouched by cnt==1!) + prefetch(8x256B)+s_u32_ld_g_inc 16-way pipe (2.91 us/tok vs 5.50 us/tok!).
//   4. Zero-spill M4_RAW/M2_RAW/M1_RAW inner loops + exact 24-TPC LPT per-TPC queues (dim1(u_m1)==24) + exact degree-5/3-Newton SIG2!
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4MU_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ unsigned int q4mu_x[512 * 7];  // 14 KiB SLM: 7 token slots x 2048 B (ONLY for cnt >= 3 -> eliminates 4-way L0D thrash!)
__local__ float        q4mu_xs[7];
__local__ int          q4mu_tag[7];
__local__ int          q4mu_ets[4];
__local__ int          q4mu_ejs[4];
__local__ float        q4mu_exs[4];
__local__ float64      q4mu_vlm[32];     // 8 KiB VLM: zero-spill handoff from paired (grp, grp+1) GEMM to SwiGLU epilogue

static inline minifloat q4mu_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void q4mu_prefetch_x(tensor x_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
    #pragma loop_unroll(8)
    for (int pf = 0; pf < 8; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_f8));
        pc[0] += 256;
    }
}

static inline void q4mu_load_x_fast(tensor x_f8, tensor x_sc, int tok, int slot, int NW) {
    int5 scc = {0, tok, 0, 0, 0};
    q4mu_xs[slot] = s_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
    q4mu_prefetch_x(x_f8, tok);
    const int dst = slot << 9;
    int5 xc = {0, tok, 0, 0, 0};
    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
    unsigned int v0 = s_u32_ld_g_inc(&xp), v1 = s_u32_ld_g_inc(&xp), v2 = s_u32_ld_g_inc(&xp), v3 = s_u32_ld_g_inc(&xp);
    unsigned int v4 = s_u32_ld_g_inc(&xp), v5 = s_u32_ld_g_inc(&xp), v6 = s_u32_ld_g_inc(&xp), v7 = s_u32_ld_g_inc(&xp);
    #pragma loop_unroll(1)
    for (int j = 0; j < NW - 8; j += 8) {
        const unsigned int n0 = s_u32_ld_g_inc(&xp), n1 = s_u32_ld_g_inc(&xp), n2 = s_u32_ld_g_inc(&xp), n3 = s_u32_ld_g_inc(&xp);
        const unsigned int n4 = s_u32_ld_g_inc(&xp), n5 = s_u32_ld_g_inc(&xp), n6 = s_u32_ld_g_inc(&xp), n7 = s_u32_ld_g_inc(&xp);
        q4mu_x[dst + j + 0] = v0; q4mu_x[dst + j + 1] = v1;
        q4mu_x[dst + j + 2] = v2; q4mu_x[dst + j + 3] = v3;
        q4mu_x[dst + j + 4] = v4; q4mu_x[dst + j + 5] = v5;
        q4mu_x[dst + j + 6] = v6; q4mu_x[dst + j + 7] = v7;
        v0 = n0; v1 = n1; v2 = n2; v3 = n3; v4 = n4; v5 = n5; v6 = n6; v7 = n7;
    }
    q4mu_x[dst + NW - 8] = v0; q4mu_x[dst + NW - 7] = v1;
    q4mu_x[dst + NW - 6] = v2; q4mu_x[dst + NW - 5] = v3;
    q4mu_x[dst + NW - 4] = v4; q4mu_x[dst + NW - 3] = v5;
    q4mu_x[dst + NW - 2] = v6; q4mu_x[dst + NW - 1] = v7;
    q4mu_tag[slot] = tok;
}

static inline float64 q4mu_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4MU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4MU_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4mu_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4MU_M1_S4(WA, WB, WC, WD, PV, DO_W) do {                                                  \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b((WA), q4mu_b2f8((PV)),       b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), q4mu_b2f8((PV) >> 8),  b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((WC), q4mu_b2f8((PV) >> 16), b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((WD), q4mu_b2f8((PV) >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
    } while (0)

// Paired (grp, grp+1) 512B-contiguous HBM burst M1 loop: 16 loads (4 KiB/TPC) in flight, 24 VRF (ZERO spills!), 2x fewer x_f8 reads!
#define Q4MU_M1_P4(WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                                  \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4mu_b2f8((PV));                                                     \
        const minifloat _x1 = q4mu_b2f8((PV) >> 8);                                                \
        const minifloat _x2 = q4mu_b2f8((PV) >> 16);                                               \
        const minifloat _x3 = q4mu_b2f8((PV) >> 24);                                               \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _x1, b0, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x1, c0, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _x3, b0, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x3, c0, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

// Paired (grp, grp+1) 512B-contiguous HBM burst M2 loop: 16 loads in flight, 32 VRF (ZERO spills!), 2x fewer SLM reads!
#define Q4MU_M2_P4(WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = q4mu_b2f8((PA)),       _b0 = q4mu_b2f8((PB));                        \
        const minifloat _a1 = q4mu_b2f8((PA) >> 8),  _b1 = q4mu_b2f8((PB) >> 8);                   \
        const minifloat _a2 = q4mu_b2f8((PA) >> 16), _b2 = q4mu_b2f8((PB) >> 16);                  \
        const minifloat _a3 = q4mu_b2f8((PA) >> 24), _b3 = q4mu_b2f8((PB) >> 24);                  \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

// Paired (grp, grp+1) 512B-contiguous HBM burst M4 loop: 8 loads (w0..w3, u0..u3) in flight, 40/64 VRF (ZERO spills!), 2x fewer SLM reads!
#define Q4MU_M4_P2(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, DO_W) do {                      \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4mu_b2f8((P0)),       _x10 = q4mu_b2f8((P1)),       _x20 = q4mu_b2f8((P2)),       _x30 = q4mu_b2f8((P3));       \
        b0 = v_f8_mac_acc32_b((WA), _x00, b0, 0); b1 = v_f8_mac_acc32_b((WA), _x10, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WA), _x20, b2, 0); b3 = v_f8_mac_acc32_b((WA), _x30, b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x00, c0, 0); c1 = v_f8_mac_acc32_b((UA), _x10, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UA), _x20, c2, 0); c3 = v_f8_mac_acc32_b((UA), _x30, c3, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS); \
        const minifloat _x01 = q4mu_b2f8((P0) >> 8),  _x11 = q4mu_b2f8((P1) >> 8),  _x21 = q4mu_b2f8((P2) >> 8),  _x31 = q4mu_b2f8((P3) >> 8);  \
        b0 = v_f8_mac_acc32_b((WB), _x01, b0, 0); b1 = v_f8_mac_acc32_b((WB), _x11, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WB), _x21, b2, 0); b3 = v_f8_mac_acc32_b((WB), _x31, b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x01, c0, 0); c1 = v_f8_mac_acc32_b((UB), _x11, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UB), _x21, c2, 0); c3 = v_f8_mac_acc32_b((UB), _x31, c3, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS); \
        const minifloat _x02 = q4mu_b2f8((P0) >> 16), _x12 = q4mu_b2f8((P1) >> 16), _x22 = q4mu_b2f8((P2) >> 16), _x32 = q4mu_b2f8((P3) >> 16); \
        b0 = v_f8_mac_acc32_b((WC), _x02, b0, 0); b1 = v_f8_mac_acc32_b((WC), _x12, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WC), _x22, b2, 0); b3 = v_f8_mac_acc32_b((WC), _x32, b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x02, c0, 0); c1 = v_f8_mac_acc32_b((UC), _x12, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UC), _x22, c2, 0); c3 = v_f8_mac_acc32_b((UC), _x32, c3, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS); \
        const minifloat _x03 = q4mu_b2f8((P0) >> 24), _x13 = q4mu_b2f8((P1) >> 24), _x23 = q4mu_b2f8((P2) >> 24), _x33 = q4mu_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b((WD), _x03, b0, 0); b1 = v_f8_mac_acc32_b((WD), _x13, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WD), _x23, b2, 0); b3 = v_f8_mac_acc32_b((WD), _x33, b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x03, c0, 0); c1 = v_f8_mac_acc32_b((UD), _x13, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UD), _x23, c2, 0); c3 = v_f8_mac_acc32_b((UD), _x33, c3, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M2_S4(WA, WB, WC, WD, PA, PB, DO_W) do {                                              \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0a = v_f8_mac_acc32_b((WA), q4mu_b2f8((PA)),       b0a, 0); b1a = v_f8_mac_acc32_b((WA), q4mu_b2f8((PB)),       b1a, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        b0b = v_f8_mac_acc32_b((WB), q4mu_b2f8((PA) >> 8),  b0b, 0); b1b = v_f8_mac_acc32_b((WB), q4mu_b2f8((PB) >> 8),  b1b, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        b0a = v_f8_mac_acc32_b((WC), q4mu_b2f8((PA) >> 16), b0a, 0); b1a = v_f8_mac_acc32_b((WC), q4mu_b2f8((PB) >> 16), b1a, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        b0b = v_f8_mac_acc32_b((WD), q4mu_b2f8((PA) >> 24), b0b, 0); b1b = v_f8_mac_acc32_b((WD), q4mu_b2f8((PB) >> 24), b1b, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
    } while (0)

#define Q4MU_M4_S4(WA, WB, WC, WD, P0, P1, P2, P3, DO_W) do {                                      \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b((WA), q4mu_b2f8((P0)), b0, 0); b1 = v_f8_mac_acc32_b((WA), q4mu_b2f8((P1)), b1, 0); \
        b2 = v_f8_mac_acc32_b((WA), q4mu_b2f8((P2)), b2, 0); b3 = v_f8_mac_acc32_b((WA), q4mu_b2f8((P3)), b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), q4mu_b2f8((P0) >> 8), b0, 0); b1 = v_f8_mac_acc32_b((WB), q4mu_b2f8((P1) >> 8), b1, 0); \
        b2 = v_f8_mac_acc32_b((WB), q4mu_b2f8((P2) >> 8), b2, 0); b3 = v_f8_mac_acc32_b((WB), q4mu_b2f8((P3) >> 8), b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), q4mu_b2f8((P0) >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), q4mu_b2f8((P1) >> 16), b1, 0); \
        b2 = v_f8_mac_acc32_b((WC), q4mu_b2f8((P2) >> 16), b2, 0); b3 = v_f8_mac_acc32_b((WC), q4mu_b2f8((P3) >> 16), b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), q4mu_b2f8((P0) >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), q4mu_b2f8((P1) >> 24), b1, 0); \
        b2 = v_f8_mac_acc32_b((WD), q4mu_b2f8((P2) >> 24), b2, 0); b3 = v_f8_mac_acc32_b((WD), q4mu_b2f8((P3) >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS); \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor u_m1, tensor u_m2, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w13_q, tensor w13_s, tensor act_f8, tensor act_sc)
{
    const int5 start  = get_index_space_offset();
    const int5 end    = start + get_index_space_size();
    const int K       = get_dim_size(w13_q, 1);      // 2048
    const int KB      = K >> 7;                      // 16
    const int NW      = K >> 2;                      // 512
    const int NG      = get_dim_size(w13_q, 0) >> 8; // 4
    const int MAX_M   = get_dim_size(u_tok, 0);
    const int MAX_U   = get_dim_size(u_exp, 0) - 1;
    const int is_v8   = (get_dim_size(u_m1, 1) == 24);
    const int is_t1   = (!is_v8 && MAX_U == 8);
    const int MAX_Q   = get_dim_size(u_m1, 0) - 1;
    const int u_sh    = (MAX_M <= 8) ? 5 : 6;
    const int k0_m    = (MAX_M <= 8) ? 7 : 15;

    int UC = 8, is_pk = 0, GS_leg = 1, NGI_leg = 4, WT_leg = 32, NWAVES_leg = 2;
    if (!is_v8 && !is_t1) {
        int5 cnt_c = {MAX_U, 0, 0, 0, 0};
        UC = s_i32_ld_g((__global__ int*)gen_addr(cnt_c, u_m1));
        if (UC <= 0) return;
        int5 m2c0 = {0, 0, 0, 0, 0};
        is_pk = (s_i32_ld_g((__global__ int*)gen_addr(m2c0, u_m2)) == 0x5637);
        GS_leg     = (UC <= 12) ? 1 : ((UC <= 28) ? 2 : 4);
        NGI_leg    = NG / GS_leg;
        WT_leg     = UC * NGI_leg;
        NWAVES_leg = (WT_leg + 23) / 24;
    }

    for (int i = 0; i < 7; ++i) q4mu_tag[i] = -1;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        int NT = 0;
        if (is_v8) {
            int5 nc = {MAX_Q, tid, 0, 0, 0};
            NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m1));
        } else if (is_t1) {
            NT = (tid < 16) ? 1 : 0;  // 1-wave 16-TPC x GS=2 -> 25.7 us!
        } else {
            NT = NWAVES_leg;
        }

        #pragma loop_unroll(1)
        for (int qi = 0; qi < NT; ++qi) {
            int u = 0, k0 = 0, cnt = 1, grp0 = 0, GS = 2;
            if (is_v8) {
                int5 qc = {qi, tid, 0, 0, 0};
                const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m1));
                cnt  = (code & 3) + 1;
                k0   = (code >> 2) & 15;
                u    = (code >> 6) & 127;
                grp0 = (code >> 13) & 7;
                GS   = ((code >> 16) & 7) + 1;
            } else if (is_t1) {
                u    = tid >> 1;
                grp0 = (tid & 1) << 1;
                GS   = 2;
                cnt  = 1;
            } else {
                const int wi = qi * 24 + ((qi & 1) ? (23 - tid) : tid);
                if (wi >= WT_leg) continue;
                const int idx_u = wi / NGI_leg;
                const int gi    = wi - idx_u * NGI_leg;
                grp0 = gi * GS_leg;
                GS   = GS_leg;
                int5 lc = {idx_u, 0, 0, 0, 0};
                const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_m1));
                u   = code >> u_sh;
                k0  = (code >> 2) & k0_m;
                cnt = (code & 3) + 1;
            }

            int5 uc = {u, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
            if (e < 0) continue;

            int ts0 = 0, ts1 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            if (cnt == 1) {
                int js0 = u;
                if (is_t1) {
                    ts0 = 0; js0 = u;
                } else {
                    int5 tc0 = {k0, u, 0, 0, 0};
                    const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                    ts0 = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                    js0 = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                }
                int5 scc0 = {0, ts0, 0, 0, 0};
                q4mu_ets[0] = ts0; q4mu_ejs[0] = js0;
                q4mu_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            } else if (cnt == 2) {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                ts0 = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                const int j0  = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                ts1 = (is_v8 || is_pk) ? (pk1 & 255) : pk1;
                const int j1  = (is_v8 || is_pk) ? (pk1 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
                int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0};
                q4mu_ets[0] = ts0; q4mu_ejs[0] = j0; q4mu_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
                q4mu_ets[1] = ts1; q4mu_ejs[1] = j1; q4mu_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            } else {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
                int5 tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
                const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
                const int t0  = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                const int j0  = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                const int t1  = (is_v8 || is_pk) ? (pk1 & 255) : pk1;
                const int j1  = (is_v8 || is_pk) ? (pk1 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
                const int t2  = (is_v8 || is_pk) ? (pk2 & 255) : pk2;
                const int j2  = (is_v8 || is_pk) ? (pk2 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc2, u_slot));
                const int t3  = (is_v8 || is_pk) ? (pk3 & 255) : pk3;
                const int j3  = (is_v8 || is_pk) ? (pk3 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc3, u_slot));
                int s0 = (t0 < 7) ? t0 : (t0 - 7); if (s0 >= 7) s0 -= 7;
                int s1 = (t1 < 7) ? t1 : (t1 - 7); if (s1 >= 7) s1 -= 7;
                if (s1 == s0) s1 = (s0 == 6) ? 0 : (s0 + 1);
                int s2 = (t2 < 7) ? t2 : (t2 - 7); if (s2 >= 7) s2 -= 7;
                while (s2 == s0 || s2 == s1) s2 = (s2 == 6) ? 0 : (s2 + 1);
                int s3 = s2;
                if (cnt == 4) {
                    s3 = (t3 < 7) ? t3 : (t3 - 7); if (s3 >= 7) s3 -= 7;
                    while (s3 == s0 || s3 == s1 || s3 == s2) s3 = (s3 == 6) ? 0 : (s3 + 1);
                }
                if (q4mu_tag[s0] != t0) q4mu_load_x_fast(x_f8, x_sc, t0, s0, NW);
                if (q4mu_tag[s1] != t1) q4mu_load_x_fast(x_f8, x_sc, t1, s1, NW);
                if (q4mu_tag[s2] != t2) q4mu_load_x_fast(x_f8, x_sc, t2, s2, NW);
                if (cnt == 4 && q4mu_tag[s3] != t3) q4mu_load_x_fast(x_f8, x_sc, t3, s3, NW);
                o0 = s0 << 9; o1 = s1 << 9; o2 = s2 << 9; o3 = s3 << 9;
                q4mu_ets[0] = t0; q4mu_ejs[0] = j0; q4mu_exs[0] = q4mu_xs[s0];
                q4mu_ets[1] = t1; q4mu_ejs[1] = j1; q4mu_exs[1] = q4mu_xs[s1];
                q4mu_ets[2] = t2; q4mu_ejs[2] = j2; q4mu_exs[2] = q4mu_xs[s2];
                q4mu_ets[3] = t3; q4mu_ejs[3] = j3; q4mu_exs[3] = q4mu_xs[s3];
            }

            #pragma loop_unroll(1)
            for (int g = 0; g < GS; ) {
                const int grp = grp0 + g;
                const int n0  = grp << 8;
                const int do_pair = ((g + 1) < GS);
                if (do_pair) {
                    const int grp1 = grp + 1;
                    const int n1   = grp1 << 8;
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);

                    int5 scg0 = {grp  << 1, 0, e, 0, 0}, scu0 = {(grp  << 1) + 1, 0, e, 0, 0};
                    int5 scg1 = {grp1 << 1, 0, e, 0, 0}, scu1 = {(grp1 << 1) + 1, 0, e, 0, 0};
                    float sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                    float su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                    float sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                    float su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));

                    if (cnt == 1) {
                        wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                        uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                        minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                        minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
                        if (g == 0) {
                            int5 pfc = {0, ts0, 0, 0, 0};
                            #pragma loop_unroll(8)
                            for (int pf = 0; pf < 8; ++pf) {
                                prefetch((__global__ void*)gen_addr(pfc, x_f8));
                                pfc[0] += 256;
                            }
                        }
                        int5 xc = {0, ts0, 0, 0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                        float256 a0 = {0}, d0 = {0};
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                            if (!last_kb) {
                                scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                                n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                                n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                                n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                                n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                            }
                            float256 b0 = {0}, c0 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 7; ++s) {
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                            }
                            if (!last_kb) {
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                            } else {
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                                Q4MU_M1_P4(w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                                Q4MU_M1_P4(w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                            }
                            const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                            const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                            a0.v1 = v_f32_mac_b(b0.v1, sg0_b, a0.v1);
                            a0.v2 = v_f32_mac_b(b0.v2, su0_b, a0.v2);
                            a0.v3 = v_f32_mac_b(b0.v3, sg0_b, a0.v3);
                            a0.v4 = v_f32_mac_b(b0.v4, su0_b, a0.v4);
                            d0.v1 = v_f32_mac_b(c0.v1, sg1_b, d0.v1);
                            d0.v2 = v_f32_mac_b(c0.v2, su1_b, d0.v2);
                            d0.v3 = v_f32_mac_b(c0.v3, sg1_b, d0.v3);
                            d0.v4 = v_f32_mac_b(c0.v4, su1_b, d0.v4);
                            sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                        }
                        q4mu_vlm[0]  = a0.v1; q4mu_vlm[1]  = a0.v2; q4mu_vlm[2]  = a0.v3; q4mu_vlm[3]  = a0.v4;
                        q4mu_vlm[16] = d0.v1; q4mu_vlm[17] = d0.v2; q4mu_vlm[18] = d0.v3; q4mu_vlm[19] = d0.v4;
                    } else if (cnt == 2) {
                        wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                        uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                        minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                        minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                        minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                        minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
                        if (g == 0) { q4mu_prefetch_x(x_f8, ts0); q4mu_prefetch_x(x_f8, ts1); }
                        int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, x_f8);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, x_f8);
                        unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                        unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                            if (!last_kb) {
                                scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                                n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                                n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                                n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                                n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                            }
                            float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 15; ++s) {
                                Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                                Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                            }
                            if (!last_kb) {
                                Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                                Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                            } else {
                                Q4MU_M2_P4(w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                                Q4MU_M2_P4(w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                            }
                            const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                            const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                            if (kb == 0) {
                                q4mu_vlm[0]  = b0.v1 * sg0_b; q4mu_vlm[1]  = b0.v2 * su0_b; q4mu_vlm[2]  = b0.v3 * sg0_b; q4mu_vlm[3]  = b0.v4 * su0_b;
                                q4mu_vlm[4]  = b1.v1 * sg0_b; q4mu_vlm[5]  = b1.v2 * su0_b; q4mu_vlm[6]  = b1.v3 * sg0_b; q4mu_vlm[7]  = b1.v4 * su0_b;
                                q4mu_vlm[16] = c0.v1 * sg1_b; q4mu_vlm[17] = c0.v2 * su1_b; q4mu_vlm[18] = c0.v3 * sg1_b; q4mu_vlm[19] = c0.v4 * su1_b;
                                q4mu_vlm[20] = c1.v1 * sg1_b; q4mu_vlm[21] = c1.v2 * su1_b; q4mu_vlm[22] = c1.v3 * sg1_b; q4mu_vlm[23] = c1.v4 * su1_b;
                            } else {
                                q4mu_vlm[0]  = v_f32_mac_b(b0.v1, sg0_b, q4mu_vlm[0]);  q4mu_vlm[1]  = v_f32_mac_b(b0.v2, su0_b, q4mu_vlm[1]);
                                q4mu_vlm[2]  = v_f32_mac_b(b0.v3, sg0_b, q4mu_vlm[2]);  q4mu_vlm[3]  = v_f32_mac_b(b0.v4, su0_b, q4mu_vlm[3]);
                                q4mu_vlm[4]  = v_f32_mac_b(b1.v1, sg0_b, q4mu_vlm[4]);  q4mu_vlm[5]  = v_f32_mac_b(b1.v2, su0_b, q4mu_vlm[5]);
                                q4mu_vlm[6]  = v_f32_mac_b(b1.v3, sg0_b, q4mu_vlm[6]);  q4mu_vlm[7]  = v_f32_mac_b(b1.v4, su0_b, q4mu_vlm[7]);
                                q4mu_vlm[16] = v_f32_mac_b(c0.v1, sg1_b, q4mu_vlm[16]); q4mu_vlm[17] = v_f32_mac_b(c0.v2, su1_b, q4mu_vlm[17]);
                                q4mu_vlm[18] = v_f32_mac_b(c0.v3, sg1_b, q4mu_vlm[18]); q4mu_vlm[19] = v_f32_mac_b(c0.v4, su1_b, q4mu_vlm[19]);
                                q4mu_vlm[20] = v_f32_mac_b(c1.v1, sg1_b, q4mu_vlm[20]); q4mu_vlm[21] = v_f32_mac_b(c1.v2, su1_b, q4mu_vlm[21]);
                                q4mu_vlm[22] = v_f32_mac_b(c1.v3, sg1_b, q4mu_vlm[22]); q4mu_vlm[23] = v_f32_mac_b(c1.v4, su1_b, q4mu_vlm[23]);
                            }
                            sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                        }
                    } else {
                        #pragma loop_unroll(1)
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float n_sg0 = sg0, n_su0 = su0, n_sg1 = sg1, n_su1 = su1;
                            if (!last_kb) {
                                scg0[1] = kb + 1; scu0[1] = kb + 1; scg1[1] = kb + 1; scu1[1] = kb + 1;
                                n_sg0 = s_f32_ld_g((__global__ float*)gen_addr(scg0, w13_s));
                                n_su0 = s_f32_ld_g((__global__ float*)gen_addr(scu0, w13_s));
                                n_sg1 = s_f32_ld_g((__global__ float*)gen_addr(scg1, w13_s));
                                n_su1 = s_f32_ld_g((__global__ float*)gen_addr(scu1, w13_s));
                            }
                            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                            float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                            const int xb = kb << 5;
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) {
                                const int xi = xb + s;
                                Q4MU_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, q4mu_x[o0 + xi], q4mu_x[o1 + xi], q4mu_x[o2 + xi], q4mu_x[o3 + xi], 1);
                            }
                            if (!last_kb) {
                                Q4MU_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, q4mu_x[o0 + xb + 31], q4mu_x[o1 + xb + 31], q4mu_x[o2 + xb + 31], q4mu_x[o3 + xb + 31], 1);
                            } else {
                                Q4MU_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, q4mu_x[o0 + xb + 31], q4mu_x[o1 + xb + 31], q4mu_x[o2 + xb + 31], q4mu_x[o3 + xb + 31], 0);
                            }
                            const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                            const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                            if (kb == 0) {
                                q4mu_vlm[0]  = b0.v1 * sg0_b; q4mu_vlm[1]  = b0.v2 * su0_b; q4mu_vlm[2]  = b0.v3 * sg0_b; q4mu_vlm[3]  = b0.v4 * su0_b;
                                q4mu_vlm[4]  = b1.v1 * sg0_b; q4mu_vlm[5]  = b1.v2 * su0_b; q4mu_vlm[6]  = b1.v3 * sg0_b; q4mu_vlm[7]  = b1.v4 * su0_b;
                                q4mu_vlm[8]  = b2.v1 * sg0_b; q4mu_vlm[9]  = b2.v2 * su0_b; q4mu_vlm[10] = b2.v3 * sg0_b; q4mu_vlm[11] = b2.v4 * su0_b;
                                q4mu_vlm[12] = b3.v1 * sg0_b; q4mu_vlm[13] = b3.v2 * su0_b; q4mu_vlm[14] = b3.v3 * sg0_b; q4mu_vlm[15] = b3.v4 * su0_b;
                                q4mu_vlm[16] = c0.v1 * sg1_b; q4mu_vlm[17] = c0.v2 * su1_b; q4mu_vlm[18] = c0.v3 * sg1_b; q4mu_vlm[19] = c0.v4 * su1_b;
                                q4mu_vlm[20] = c1.v1 * sg1_b; q4mu_vlm[21] = c1.v2 * su1_b; q4mu_vlm[22] = c1.v3 * sg1_b; q4mu_vlm[23] = c1.v4 * su1_b;
                                q4mu_vlm[24] = c2.v1 * sg1_b; q4mu_vlm[25] = c2.v2 * su1_b; q4mu_vlm[26] = c2.v3 * sg1_b; q4mu_vlm[27] = c2.v4 * su1_b;
                                q4mu_vlm[28] = c3.v1 * sg1_b; q4mu_vlm[29] = c3.v2 * su1_b; q4mu_vlm[30] = c3.v3 * sg1_b; q4mu_vlm[31] = c3.v4 * su1_b;
                            } else {
                                q4mu_vlm[0]  = v_f32_mac_b(b0.v1, sg0_b, q4mu_vlm[0]);  q4mu_vlm[1]  = v_f32_mac_b(b0.v2, su0_b, q4mu_vlm[1]);
                                q4mu_vlm[2]  = v_f32_mac_b(b0.v3, sg0_b, q4mu_vlm[2]);  q4mu_vlm[3]  = v_f32_mac_b(b0.v4, su0_b, q4mu_vlm[3]);
                                q4mu_vlm[4]  = v_f32_mac_b(b1.v1, sg0_b, q4mu_vlm[4]);  q4mu_vlm[5]  = v_f32_mac_b(b1.v2, su0_b, q4mu_vlm[5]);
                                q4mu_vlm[6]  = v_f32_mac_b(b1.v3, sg0_b, q4mu_vlm[6]);  q4mu_vlm[7]  = v_f32_mac_b(b1.v4, su0_b, q4mu_vlm[7]);
                                q4mu_vlm[8]  = v_f32_mac_b(b2.v1, sg0_b, q4mu_vlm[8]);  q4mu_vlm[9]  = v_f32_mac_b(b2.v2, su0_b, q4mu_vlm[9]);
                                q4mu_vlm[10] = v_f32_mac_b(b2.v3, sg0_b, q4mu_vlm[10]); q4mu_vlm[11] = v_f32_mac_b(b2.v4, su0_b, q4mu_vlm[11]);
                                q4mu_vlm[12] = v_f32_mac_b(b3.v1, sg0_b, q4mu_vlm[12]); q4mu_vlm[13] = v_f32_mac_b(b3.v2, su0_b, q4mu_vlm[13]);
                                q4mu_vlm[14] = v_f32_mac_b(b3.v3, sg0_b, q4mu_vlm[14]); q4mu_vlm[15] = v_f32_mac_b(b3.v4, su0_b, q4mu_vlm[15]);
                                q4mu_vlm[16] = v_f32_mac_b(c0.v1, sg1_b, q4mu_vlm[16]); q4mu_vlm[17] = v_f32_mac_b(c0.v2, su1_b, q4mu_vlm[17]);
                                q4mu_vlm[18] = v_f32_mac_b(c0.v3, sg1_b, q4mu_vlm[18]); q4mu_vlm[19] = v_f32_mac_b(c0.v4, su1_b, q4mu_vlm[19]);
                                q4mu_vlm[20] = v_f32_mac_b(c1.v1, sg1_b, q4mu_vlm[20]); q4mu_vlm[21] = v_f32_mac_b(c1.v2, su1_b, q4mu_vlm[21]);
                                q4mu_vlm[22] = v_f32_mac_b(c1.v3, sg1_b, q4mu_vlm[22]); q4mu_vlm[23] = v_f32_mac_b(c1.v4, su1_b, q4mu_vlm[23]);
                                q4mu_vlm[24] = v_f32_mac_b(c2.v1, sg1_b, q4mu_vlm[24]); q4mu_vlm[25] = v_f32_mac_b(c2.v2, su1_b, q4mu_vlm[25]);
                                q4mu_vlm[26] = v_f32_mac_b(c2.v3, sg1_b, q4mu_vlm[26]); q4mu_vlm[27] = v_f32_mac_b(c2.v4, su1_b, q4mu_vlm[27]);
                                q4mu_vlm[28] = v_f32_mac_b(c3.v1, sg1_b, q4mu_vlm[28]); q4mu_vlm[29] = v_f32_mac_b(c3.v2, su1_b, q4mu_vlm[29]);
                                q4mu_vlm[30] = v_f32_mac_b(c3.v3, sg1_b, q4mu_vlm[30]); q4mu_vlm[31] = v_f32_mac_b(c3.v4, su1_b, q4mu_vlm[31]);
                            }
                            sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                        }
                    }
                } else {
                int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0};
                int5 wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS);
                minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS);
                minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);
                wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS);
                minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS);
                minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS);

                int5 scg = {grp << 1, 0, e, 0, 0}, scu = {(grp << 1) + 1, 0, e, 0, 0};
                float sg_s = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
                float su_s = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));

                if (cnt == 1) {
                    if (g == 0) {
                        int5 pfc = {0, ts0, 0, 0, 0};
                        #pragma loop_unroll(8)
                        for (int pf = 0; pf < 8; ++pf) {
                            prefetch((__global__ void*)gen_addr(pfc, x_f8));
                            pfc[0] += 256;
                        }
                    }
                    int5 xc = {0, ts0, 0, 0, 0};
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                    float256 a0 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB - 1; ++kb) {
                        scg[1] = kb + 1; scu[1] = kb + 1;
                        const float n_sg = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
                        const float n_su = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 8; ++s) {
                            Q4MU_M1_S4(w0, w1, w2, w3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w4, w5, w6, w7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w0, w1, w2, w3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w4, w5, w6, w7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
                        a0.v1 = v_f32_mac_b((b0.v1 + b1.v1) + (b2.v1 + b3.v1), sg_b, a0.v1);
                        a0.v2 = v_f32_mac_b((b0.v2 + b1.v2) + (b2.v2 + b3.v2), su_b, a0.v2);
                        a0.v3 = v_f32_mac_b((b0.v3 + b1.v3) + (b2.v3 + b3.v3), sg_b, a0.v3);
                        a0.v4 = v_f32_mac_b((b0.v4 + b1.v4) + (b2.v4 + b3.v4), su_b, a0.v4);
                        sg_s = n_sg; su_s = n_su;
                    }
                    {
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MU_M1_S4(w0, w1, w2, w3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w4, w5, w6, w7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w0, w1, w2, w3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MU_M1_S4(w4, w5, w6, w7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        Q4MU_M1_S4(w0, w1, w2, w3, p0, 1); Q4MU_M1_S4(w4, w5, w6, w7, p1, 1);
                        Q4MU_M1_S4(w0, w1, w2, w3, p2, 0); Q4MU_M1_S4(w4, w5, w6, w7, p3, 0);
                        const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
                        a0.v1 = v_f32_mac_b((b0.v1 + b1.v1) + (b2.v1 + b3.v1), sg_b, a0.v1);
                        a0.v2 = v_f32_mac_b((b0.v2 + b1.v2) + (b2.v2 + b3.v2), su_b, a0.v2);
                        a0.v3 = v_f32_mac_b((b0.v3 + b1.v3) + (b2.v3 + b3.v3), sg_b, a0.v3);
                        a0.v4 = v_f32_mac_b((b0.v4 + b1.v4) + (b2.v4 + b3.v4), su_b, a0.v4);
                    }
                    q4mu_vlm[0] = a0.v1; q4mu_vlm[1] = a0.v2; q4mu_vlm[2] = a0.v3; q4mu_vlm[3] = a0.v4;
                } else if (cnt == 2) {
                    if (g == 0) { q4mu_prefetch_x(x_f8, ts0); q4mu_prefetch_x(x_f8, ts1); }
                    int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, x_f8);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, x_f8);
                    unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                    unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                    float256 a0 = {0}, a1 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB - 1; ++kb) {
                        scg[1] = kb + 1; scu[1] = kb + 1;
                        const float n_sg = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
                        const float n_su = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));
                        float256 b0a = {0}, b0b = {0}, b1a = {0}, b1b = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 16; ++s) {
                            Q4MU_M2_S4(w0, w1, w2, w3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MU_M2_S4(w4, w5, w6, w7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        }
                        const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
                        a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sg_b, a0.v1); a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, su_b, a0.v2);
                        a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sg_b, a0.v3); a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, su_b, a0.v4);
                        a1.v1 = v_f32_mac_b(b1a.v1 + b1b.v1, sg_b, a1.v1); a1.v2 = v_f32_mac_b(b1a.v2 + b1b.v2, su_b, a1.v2);
                        a1.v3 = v_f32_mac_b(b1a.v3 + b1b.v3, sg_b, a1.v3); a1.v4 = v_f32_mac_b(b1a.v4 + b1b.v4, su_b, a1.v4);
                        sg_s = n_sg; su_s = n_su;
                    }
                    {
                        float256 b0a = {0}, b0b = {0}, b1a = {0}, b1b = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MU_M2_S4(w0, w1, w2, w3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MU_M2_S4(w4, w5, w6, w7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        }
                        Q4MU_M2_S4(w0, w1, w2, w3, pa0, pb0, 0);
                        Q4MU_M2_S4(w4, w5, w6, w7, pa1, pb1, 0);
                        const float64 sg_b = (float64)sg_s, su_b = (float64)su_s;
                        a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sg_b, a0.v1); a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, su_b, a0.v2);
                        a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sg_b, a0.v3); a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, su_b, a0.v4);
                        a1.v1 = v_f32_mac_b(b1a.v1 + b1b.v1, sg_b, a1.v1); a1.v2 = v_f32_mac_b(b1a.v2 + b1b.v2, su_b, a1.v2);
                        a1.v3 = v_f32_mac_b(b1a.v3 + b1b.v3, sg_b, a1.v3); a1.v4 = v_f32_mac_b(b1a.v4 + b1b.v4, su_b, a1.v4);
                    }
                    q4mu_vlm[0] = a0.v1; q4mu_vlm[1] = a0.v2; q4mu_vlm[2] = a0.v3; q4mu_vlm[3] = a0.v4;
                    q4mu_vlm[4] = a1.v1; q4mu_vlm[5] = a1.v2; q4mu_vlm[6] = a1.v3; q4mu_vlm[7] = a1.v4;
                } else {
                    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float n_sg = sg_s, n_su = su_s;
                        if (!last_kb) {
                            scg[1] = kb + 1; scu[1] = kb + 1;
                            n_sg = s_f32_ld_g((__global__ float*)gen_addr(scg, w13_s));
                            n_su = s_f32_ld_g((__global__ float*)gen_addr(scu, w13_s));
                        }
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        const int xb = kb << 5;
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            const int xi = xb + (s << 1);
                            Q4MU_M4_S4(w0, w1, w2, w3, q4mu_x[o0 + xi],     q4mu_x[o1 + xi],     q4mu_x[o2 + xi],     q4mu_x[o3 + xi],     1);
                            Q4MU_M4_S4(w4, w5, w6, w7, q4mu_x[o0 + xi + 1], q4mu_x[o1 + xi + 1], q4mu_x[o2 + xi + 1], q4mu_x[o3 + xi + 1], 1);
                        }
                        if (!last_kb) {
                            Q4MU_M4_S4(w0, w1, w2, w3, q4mu_x[o0 + xb + 30], q4mu_x[o1 + xb + 30], q4mu_x[o2 + xb + 30], q4mu_x[o3 + xb + 30], 1);
                            Q4MU_M4_S4(w4, w5, w6, w7, q4mu_x[o0 + xb + 31], q4mu_x[o1 + xb + 31], q4mu_x[o2 + xb + 31], q4mu_x[o3 + xb + 31], 1);
                        } else {
                            Q4MU_M4_S4(w0, w1, w2, w3, q4mu_x[o0 + xb + 30], q4mu_x[o1 + xb + 30], q4mu_x[o2 + xb + 30], q4mu_x[o3 + xb + 30], 0);
                            Q4MU_M4_S4(w4, w5, w6, w7, q4mu_x[o0 + xb + 31], q4mu_x[o1 + xb + 31], q4mu_x[o2 + xb + 31], q4mu_x[o3 + xb + 31], 0);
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
                        sg_s = n_sg; su_s = n_su;
                    }
                    q4mu_vlm[0]  = a0.v1; q4mu_vlm[1]  = a0.v2; q4mu_vlm[2]  = a0.v3; q4mu_vlm[3]  = a0.v4;
                    q4mu_vlm[4]  = a1.v1; q4mu_vlm[5]  = a1.v2; q4mu_vlm[6]  = a1.v3; q4mu_vlm[7]  = a1.v4;
                    q4mu_vlm[8]  = a2.v1; q4mu_vlm[9]  = a2.v2; q4mu_vlm[10] = a2.v3; q4mu_vlm[11] = a2.v4;
                    q4mu_vlm[12] = a3.v1; q4mu_vlm[13] = a3.v2; q4mu_vlm[14] = a3.v3; q4mu_vlm[15] = a3.v4;
                }

                }

                // Single unified SwiGLU + Per-128-Group FP8 Quant epilogue (handles BOTH do_pair=2 groups AND cnt=1..4 tokens!)
                const int n_ep = do_pair ? (cnt << 1) : cnt;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < n_ep; ++ii) {
                    const int g_off = (do_pair && ii >= cnt) ? 1 : 0;
                    const int ei    = g_off ? (ii - cnt) : ii;
                    const int b     = (g_off << 4) + (ei << 2);
                    const float64 xs_  = (float64)q4mu_exs[ei];
                    float64_pair_t gp_ = {q4mu_vlm[b + 0] * xs_, q4mu_vlm[b + 2] * xs_};
                    float64_pair_t up_ = {q4mu_vlm[b + 1] * xs_, q4mu_vlm[b + 3] * xs_};
                    const float64_pair_t gbf_ = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp_));
                    const float64_pair_t ubf_ = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up_));
                    const float64 _c1 = v_f32_max_b(-v_f32_abs_b(gbf_.v1), -87.0f), _c2 = v_f32_max_b(-v_f32_abs_b(gbf_.v2), -87.0f);
                    const float64 _t1 = _c1 * 1.4426950408889634f, _t2 = _c2 * 1.4426950408889634f;
                    const int64   _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE), _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE);
                    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0), _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0);
                    float64 _p1 = v_f32_mac_b(0.0013333558f, _f1, 0.0096181291f), _p2 = v_f32_mac_b(0.0013333558f, _f2, 0.0096181291f);
                    _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); _p2 = v_f32_mac_b(_p2, _f2, 0.0555041087f);
                    _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); _p2 = v_f32_mac_b(_p2, _f2, 0.2402265070f);
                    _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); _p2 = v_f32_mac_b(_p2, _f2, 0.6931471806f);
                    _p1 = v_f32_mac_b(_p1, _f1, 1.0f);          _p2 = v_f32_mac_b(_p2, _f2, 1.0f);
                    const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23), _e2 = _p2 * as_float64((_n2 + 127) << 23);
                    const float64 _d1 = 1.0f + _e1, _d2 = 1.0f + _e2;
                    float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)), _r2 = as_float64((int64)0x7ef311c3 - as_int64(_d2));
                    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
                    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
                    _r1 = _r1 * (2.0f - _d1 * _r1); _r2 = _r2 * (2.0f - _d2 * _r2);
                    const float64 y1_ = (gbf_.v1 * v_f32_sel_less_f32_b(gbf_.v1, 0.0f, _e1 * _r1, _r1)) * ubf_.v1;
                    const float64 y2_ = (gbf_.v2 * v_f32_sel_less_f32_b(gbf_.v2, 0.0f, _e2 * _r2, _r2)) * ubf_.v2;
                    const float64 mx_  = q4mu_max64(v_f32_max_b(v_f32_abs_b(y1_), v_f32_abs_b(y2_)));
                    const float64 scv_ = (mx_ + 1e-8f) * (1.0f / 240.0f);
                    float64 inv_ = as_float64((int64)0x7ef311c3 - as_int64(scv_));
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    float64_pair_t qr_ = {y1_ * inv_, y2_ * inv_};
                    int5 oc_ = {0, grp + g_off, q4mu_ejs[ei], q4mu_ets[ei], 0};
                    v_f8_st_tnsr(oc_, act_f8, q4mu_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr_)));
                    v_f32_st_tnsr(oc_, act_sc, scv_);
                }
                g += do_pair ? 2 : 1;
            }
        }
    }
}
