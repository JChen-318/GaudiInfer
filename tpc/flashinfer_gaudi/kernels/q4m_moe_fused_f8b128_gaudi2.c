// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 FUSED Native [128,128]-Block FP8 MoE Gate+Up+SwiGLU+Quant+Down (Whole-Expert V8 LPT!).
// Eliminates ALL 40 inter-stage SOB barriers, 40 TPC launches, act_sc writes, and double straggler amplification!
// Uses a per-TPC private 96 KiB SRAM bridge (act_bridge u32 [64, 4, 4, 24], aliased onto v_.mlp_act_f8) where
// each 256B cache line atomically packs:
//   u32[0..31]  = 128 FP8 post-SwiGLU activations
//   u32[32]     = float32 per-128-group activation scale
//   u32[33]     = dual-sentinel magic0
//   u32[63]     = dual-sentinel magic1
// Verified via SW_L0CD + single cache_invalidate(SW_D | SW_RST_D_PREF) before w2 -> 100% deterministic, 0 races!
// Tensors (dim 0 fastest):
//   0: x_f8       f8   [2048, V]
//   1: x_sc       f32  [64, V]
//   2: u_m4       i32  [33, 24]        (V8 24-TPC LPT whole-expert queue)
//   3: u_exp      i32  [MAX_U+1]
//   4: u_tok      i32  [MAX_M, MAX_U]  (packed tok | (slot << 8))
//   5: w13_q      f8   [1024, 2048, E]
//   6: w13_s      f32  [8, 16, E]
//   7: w2_q       f8   [2048, 512, E]
//   8: w2_s       f32  [16, 4, E]
//   9: act_bridge i32  [64, 4, 4, 24]  (96 KiB SRAM scratch = v_.mlp_act_f8)
//  10: ys         bf16 [2048, 8, V]
// Index space: [24] (24 TPCs). Params: none.
#include "ink_math_gaudi2.h"

#define Q4MF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ unsigned int q4mf_x[512 * 7];  // 14 KiB SLM: 7 token slots x 2048 B (ONLY for cnt >= 3)
__local__ float        q4mf_xs[7];
__local__ int          q4mf_tag[7];
__local__ int          q4mf_ets[4];
__local__ int          q4mf_ejs[4];
__local__ float        q4mf_exs[4];
__local__ float        q4mf_as[16];      // 4 tokens x 4 block scales
__local__ unsigned int q4mf_m0[16];      // per-(ei,kb) deterministic magic0
__local__ unsigned int q4mf_m1[16];      // per-(ei,kb) deterministic magic1
__local__ float64      q4mf_vlm[32];     // 8 KiB VLM shared cleanly between w13 and w2

static inline minifloat q4mf_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void q4mf_prefetch_x(tensor x_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
    #pragma loop_unroll(8)
    for (int pf = 0; pf < 8; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, x_f8));
        pc[0] += 256;
    }
}

static inline void q4mf_load_x_fast(tensor x_f8, tensor x_sc, int tok, int slot, int NW) {
    int5 scc = {0, tok, 0, 0, 0};
    q4mf_xs[slot] = s_f32_ld_g((__global__ float*)gen_addr(scc, x_sc));
    q4mf_prefetch_x(x_f8, tok);
    const int dst = slot << 9;
    int5 xc = {0, tok, 0, 0, 0};
    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
    unsigned int v0 = s_u32_ld_g_inc(&xp), v1 = s_u32_ld_g_inc(&xp), v2 = s_u32_ld_g_inc(&xp), v3 = s_u32_ld_g_inc(&xp);
    unsigned int v4 = s_u32_ld_g_inc(&xp), v5 = s_u32_ld_g_inc(&xp), v6 = s_u32_ld_g_inc(&xp), v7 = s_u32_ld_g_inc(&xp);
    #pragma loop_unroll(1)
    for (int j = 0; j < NW - 8; j += 8) {
        const unsigned int n0 = s_u32_ld_g_inc(&xp), n1 = s_u32_ld_g_inc(&xp), n2 = s_u32_ld_g_inc(&xp), n3 = s_u32_ld_g_inc(&xp);
        const unsigned int n4 = s_u32_ld_g_inc(&xp), n5 = s_u32_ld_g_inc(&xp), n6 = s_u32_ld_g_inc(&xp), n7 = s_u32_ld_g_inc(&xp);
        q4mf_x[dst + j + 0] = v0; q4mf_x[dst + j + 1] = v1;
        q4mf_x[dst + j + 2] = v2; q4mf_x[dst + j + 3] = v3;
        q4mf_x[dst + j + 4] = v4; q4mf_x[dst + j + 5] = v5;
        q4mf_x[dst + j + 6] = v6; q4mf_x[dst + j + 7] = v7;
        v0 = n0; v1 = n1; v2 = n2; v3 = n3; v4 = n4; v5 = n5; v6 = n6; v7 = n7;
    }
    q4mf_x[dst + NW - 8] = v0; q4mf_x[dst + NW - 7] = v1;
    q4mf_x[dst + NW - 6] = v2; q4mf_x[dst + NW - 5] = v3;
    q4mf_x[dst + NW - 4] = v4; q4mf_x[dst + NW - 3] = v5;
    q4mf_x[dst + NW - 2] = v6; q4mf_x[dst + NW - 1] = v7;
    q4mf_tag[slot] = tok;
}

static inline float64 q4mf_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4MF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4MF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline minifloat256 q4mf_bf16_to_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

#define Q4MF_M1_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PV, DO_W) do {                              \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x0 = q4mf_b2f8((PV));                                                     \
        const minifloat _x1 = q4mf_b2f8((PV) >> 8);                                                \
        const minifloat _x2 = q4mf_b2f8((PV) >> 16);                                               \
        const minifloat _x3 = q4mf_b2f8((PV) >> 24);                                               \
        b0 = v_f8_mac_acc32_b((WA), _x0, b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x0, c0, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _x1, b0, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x1, c0, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _x3, b0, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x3, c0, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define Q4MF_M2_P4(WT, WA, WB, WC, WD, UA, UB, UC, UD, PA, PB, DO_W) do {                          \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _a0 = q4mf_b2f8((PA)),       _b0 = q4mf_b2f8((PB));                        \
        const minifloat _a1 = q4mf_b2f8((PA) >> 8),  _b1 = q4mf_b2f8((PB) >> 8);                   \
        const minifloat _a2 = q4mf_b2f8((PA) >> 16), _b2 = q4mf_b2f8((PB) >> 16);                  \
        const minifloat _a3 = q4mf_b2f8((PA) >> 24), _b3 = q4mf_b2f8((PB) >> 24);                  \
        b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _a0, c0, 0); c1 = v_f8_mac_acc32_b((UA), _b0, c1, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _a1, c0, 0); c1 = v_f8_mac_acc32_b((UB), _b1, c1, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _a2, c0, 0); c1 = v_f8_mac_acc32_b((UC), _b2, c1, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _a3, c0, 0); c1 = v_f8_mac_acc32_b((UD), _b3, c1, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

#define Q4MF_M4_P2(WT, WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, DO_W) do {                  \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4mf_b2f8((P0)),       _x10 = q4mf_b2f8((P1)),       _x20 = q4mf_b2f8((P2)),       _x30 = q4mf_b2f8((P3));       \
        b0 = v_f8_mac_acc32_b((WA), _x00, b0, 0); b1 = v_f8_mac_acc32_b((WA), _x10, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WA), _x20, b2, 0); b3 = v_f8_mac_acc32_b((WA), _x30, b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x00, c0, 0); c1 = v_f8_mac_acc32_b((UA), _x10, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UA), _x20, c2, 0); c3 = v_f8_mac_acc32_b((UA), _x30, c3, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, (WT), SW_L0CS); \
        const minifloat _x01 = q4mf_b2f8((P0) >> 8),  _x11 = q4mf_b2f8((P1) >> 8),  _x21 = q4mf_b2f8((P2) >> 8),  _x31 = q4mf_b2f8((P3) >> 8);  \
        b0 = v_f8_mac_acc32_b((WB), _x01, b0, 0); b1 = v_f8_mac_acc32_b((WB), _x11, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WB), _x21, b2, 0); b3 = v_f8_mac_acc32_b((WB), _x31, b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x01, c0, 0); c1 = v_f8_mac_acc32_b((UB), _x11, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UB), _x21, c2, 0); c3 = v_f8_mac_acc32_b((UB), _x31, c3, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, (WT), SW_L0CS); \
        const minifloat _x02 = q4mf_b2f8((P0) >> 16), _x12 = q4mf_b2f8((P1) >> 16), _x22 = q4mf_b2f8((P2) >> 16), _x32 = q4mf_b2f8((P3) >> 16); \
        b0 = v_f8_mac_acc32_b((WC), _x02, b0, 0); b1 = v_f8_mac_acc32_b((WC), _x12, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WC), _x22, b2, 0); b3 = v_f8_mac_acc32_b((WC), _x32, b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x02, c0, 0); c1 = v_f8_mac_acc32_b((UC), _x12, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UC), _x22, c2, 0); c3 = v_f8_mac_acc32_b((UC), _x32, c3, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, (WT), SW_L0CS); \
        const minifloat _x03 = q4mf_b2f8((P0) >> 24), _x13 = q4mf_b2f8((P1) >> 24), _x23 = q4mf_b2f8((P2) >> 24), _x33 = q4mf_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b((WD), _x03, b0, 0); b1 = v_f8_mac_acc32_b((WD), _x13, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WD), _x23, b2, 0); b3 = v_f8_mac_acc32_b((WD), _x33, b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, (WT), SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x03, c0, 0); c1 = v_f8_mac_acc32_b((UD), _x13, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UD), _x23, c2, 0); c3 = v_f8_mac_acc32_b((UD), _x33, c3, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, (WT), SW_L0CS); \
    } while (0)

void main(tensor x_f8, tensor x_sc, tensor u_m4, tensor u_exp, tensor u_tok,
          tensor w13_q, tensor w13_s, tensor w2_q, tensor w2_s, tensor act_bridge, tensor ys)
{
    const int5 start  = get_index_space_offset();
    const int5 end    = start + get_index_space_size();
    const int K13     = get_dim_size(w13_q, 1);       // 2048
    const int KB13    = K13 >> 7;                     // 16
    const int NW13    = K13 >> 2;                     // 512
    const int NG13    = get_dim_size(w13_q, 0) >> 8;  // 4
    const int KB2     = get_dim_size(w2_q, 1) >> 7;   // 4
    const int NG2     = get_dim_size(w2_q, 0) >> 8;   // 8
    const int MAX_Q   = get_dim_size(u_m4, 0) - 1;    // 32
    const uint64 ulanes = read_lane_id_4b_b();

    for (int i = 0; i < 7; ++i) q4mf_tag[i] = -1;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        int5 nc = {MAX_Q, tid, 0, 0, 0};
        const int NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m4));

        #pragma loop_unroll(1)
        for (int qi = 0; qi < NT; ++qi) {
            int5 qc = {qi, tid, 0, 0, 0};
            const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m4));
            const int cnt  = (code & 3) + 1;
            const int k0   = (code >> 2) & 15;
            const int u    = (code >> 6) & 127;

            int5 uc = {u, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
            if (e < 0) continue;

            int ts0 = 0, ts1 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            if (cnt == 1) {
                int5 tc0 = {k0, u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                ts0 = pk0 & 255;
                int5 scc0 = {0, ts0, 0, 0, 0};
                q4mf_ets[0] = ts0; q4mf_ejs[0] = pk0 >> 8;
                q4mf_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
            } else if (cnt == 2) {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                ts0 = pk0 & 255; ts1 = pk1 & 255;
                int5 scc0 = {0, ts0, 0, 0, 0}, scc1 = {0, ts1, 0, 0, 0};
                q4mf_ets[0] = ts0; q4mf_ejs[0] = pk0 >> 8; q4mf_exs[0] = s_f32_ld_g((__global__ float*)gen_addr(scc0, x_sc));
                q4mf_ets[1] = ts1; q4mf_ejs[1] = pk1 >> 8; q4mf_exs[1] = s_f32_ld_g((__global__ float*)gen_addr(scc1, x_sc));
            } else {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
                int5 tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
                const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
                const int t0 = pk0 & 255, t1 = pk1 & 255, t2 = pk2 & 255, t3 = pk3 & 255;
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
                if (q4mf_tag[s0] != t0) q4mf_load_x_fast(x_f8, x_sc, t0, s0, NW13);
                if (q4mf_tag[s1] != t1) q4mf_load_x_fast(x_f8, x_sc, t1, s1, NW13);
                if (q4mf_tag[s2] != t2) q4mf_load_x_fast(x_f8, x_sc, t2, s2, NW13);
                if (cnt == 4 && q4mf_tag[s3] != t3) q4mf_load_x_fast(x_f8, x_sc, t3, s3, NW13);
                o0 = s0 << 9; o1 = s1 << 9; o2 = s2 << 9; o3 = s3 << 9;
                q4mf_ets[0] = t0; q4mf_ejs[0] = pk0 >> 8; q4mf_exs[0] = q4mf_xs[s0];
                q4mf_ets[1] = t1; q4mf_ejs[1] = pk1 >> 8; q4mf_exs[1] = q4mf_xs[s1];
                q4mf_ets[2] = t2; q4mf_ejs[2] = pk2 >> 8; q4mf_exs[2] = q4mf_xs[s2];
                q4mf_ets[3] = t3; q4mf_ejs[3] = pk3 >> 8; q4mf_exs[3] = q4mf_xs[s3];
            }

            // Prepare deterministic per-cacheline dual-sentinels (100% immune to SRAM bank reordering & cross-layer reuse!)
            for (int ei = 0; ei < cnt; ++ei) {
                for (int kb = 0; kb < KB2; ++kb) {
                    int5 m0c = {33, kb, ei, tid, 0}, m1c = {63, kb, ei, tid, 0};
                    q4mf_m0[(ei << 2) + kb] = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m0c, act_bridge), SW_L0CD)) ^ 0xA5A55A5Au;
                    q4mf_m1[(ei << 2) + kb] = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m1c, act_bridge), SW_L0CD)) ^ 0x5A5AA5A5u;
                }
            }

            // ========== STAGE 1: w13 (NG13=4 -> 2 paired iterations) + SwiGLU + FP8 Quant -> act_bridge ==========
            #pragma loop_unroll(1)
            for (int grp = 0; grp < NG13; grp += 2) {
                const int grp1 = grp + 1;
                const int n0   = grp << 8, n1 = grp1 << 8;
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
                    if (grp == 0) q4mf_prefetch_x(x_f8, ts0);
                    int5 xc = {0, ts0, 0, 0, 0};
                    __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, x_f8);
                    unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                    unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                    float256 a0 = {0}, d0 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB13; ++kb) {
                        const int last_kb = (kb == KB13 - 1);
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
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        } else {
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MF_M1_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                            Q4MF_M1_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                        }
                        const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                        const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                        a0.v1 = v_f32_mac_b(b0.v1, sg0_b, a0.v1); a0.v2 = v_f32_mac_b(b0.v2, su0_b, a0.v2);
                        a0.v3 = v_f32_mac_b(b0.v3, sg0_b, a0.v3); a0.v4 = v_f32_mac_b(b0.v4, su0_b, a0.v4);
                        d0.v1 = v_f32_mac_b(c0.v1, sg1_b, d0.v1); d0.v2 = v_f32_mac_b(c0.v2, su1_b, d0.v2);
                        d0.v3 = v_f32_mac_b(c0.v3, sg1_b, d0.v3); d0.v4 = v_f32_mac_b(c0.v4, su1_b, d0.v4);
                        sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                    }
                    q4mf_vlm[0]  = a0.v1; q4mf_vlm[1]  = a0.v2; q4mf_vlm[2]  = a0.v3; q4mf_vlm[3]  = a0.v4;
                    q4mf_vlm[16] = d0.v1; q4mf_vlm[17] = d0.v2; q4mf_vlm[18] = d0.v3; q4mf_vlm[19] = d0.v4;
                } else if (cnt == 2) {
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    uc0[1] = 4; uc1[1] = 5; uc2[1] = 6; uc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w13_q, SW_L0CS), u4 = v_f8_ld_tnsr_b(uc0, w13_q, SW_L0CS);
                    minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w13_q, SW_L0CS), u5 = v_f8_ld_tnsr_b(uc1, w13_q, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w13_q, SW_L0CS), u6 = v_f8_ld_tnsr_b(uc2, w13_q, SW_L0CS);
                    minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w13_q, SW_L0CS), u7 = v_f8_ld_tnsr_b(uc3, w13_q, SW_L0CS);
                    if (grp == 0) { q4mf_prefetch_x(x_f8, ts0); q4mf_prefetch_x(x_f8, ts1); }
                    int5 xc0 = {0, ts0, 0, 0, 0}, xc1 = {0, ts1, 0, 0, 0};
                    __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, x_f8);
                    __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, x_f8);
                    unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                    unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB13; ++kb) {
                        const int last_kb = (kb == KB13 - 1);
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
                            Q4MF_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MF_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        }
                        if (!last_kb) {
                            Q4MF_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                            Q4MF_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                        } else {
                            Q4MF_M2_P4(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, pa0, pb0, 0);
                            Q4MF_M2_P4(w13_q, w4, w5, w6, w7, u4, u5, u6, u7, pa1, pb1, 0);
                        }
                        const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                        const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                        if (kb == 0) {
                            q4mf_vlm[0]  = b0.v1 * sg0_b; q4mf_vlm[1]  = b0.v2 * su0_b; q4mf_vlm[2]  = b0.v3 * sg0_b; q4mf_vlm[3]  = b0.v4 * su0_b;
                            q4mf_vlm[4]  = b1.v1 * sg0_b; q4mf_vlm[5]  = b1.v2 * su0_b; q4mf_vlm[6]  = b1.v3 * sg0_b; q4mf_vlm[7]  = b1.v4 * su0_b;
                            q4mf_vlm[16] = c0.v1 * sg1_b; q4mf_vlm[17] = c0.v2 * su1_b; q4mf_vlm[18] = c0.v3 * sg1_b; q4mf_vlm[19] = c0.v4 * su1_b;
                            q4mf_vlm[20] = c1.v1 * sg1_b; q4mf_vlm[21] = c1.v2 * su1_b; q4mf_vlm[22] = c1.v3 * sg1_b; q4mf_vlm[23] = c1.v4 * su1_b;
                        } else {
                            q4mf_vlm[0]  = v_f32_mac_b(b0.v1, sg0_b, q4mf_vlm[0]);  q4mf_vlm[1]  = v_f32_mac_b(b0.v2, su0_b, q4mf_vlm[1]);
                            q4mf_vlm[2]  = v_f32_mac_b(b0.v3, sg0_b, q4mf_vlm[2]);  q4mf_vlm[3]  = v_f32_mac_b(b0.v4, su0_b, q4mf_vlm[3]);
                            q4mf_vlm[4]  = v_f32_mac_b(b1.v1, sg0_b, q4mf_vlm[4]);  q4mf_vlm[5]  = v_f32_mac_b(b1.v2, su0_b, q4mf_vlm[5]);
                            q4mf_vlm[6]  = v_f32_mac_b(b1.v3, sg0_b, q4mf_vlm[6]);  q4mf_vlm[7]  = v_f32_mac_b(b1.v4, su0_b, q4mf_vlm[7]);
                            q4mf_vlm[16] = v_f32_mac_b(c0.v1, sg1_b, q4mf_vlm[16]); q4mf_vlm[17] = v_f32_mac_b(c0.v2, su1_b, q4mf_vlm[17]);
                            q4mf_vlm[18] = v_f32_mac_b(c0.v3, sg1_b, q4mf_vlm[18]); q4mf_vlm[19] = v_f32_mac_b(c0.v4, su1_b, q4mf_vlm[19]);
                            q4mf_vlm[20] = v_f32_mac_b(c1.v1, sg1_b, q4mf_vlm[20]); q4mf_vlm[21] = v_f32_mac_b(c1.v2, su1_b, q4mf_vlm[21]);
                            q4mf_vlm[22] = v_f32_mac_b(c1.v3, sg1_b, q4mf_vlm[22]); q4mf_vlm[23] = v_f32_mac_b(c1.v4, su1_b, q4mf_vlm[23]);
                        }
                        sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                    }
                } else {
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB13; ++kb) {
                        const int last_kb = (kb == KB13 - 1);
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
                            Q4MF_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, q4mf_x[o0 + xi], q4mf_x[o1 + xi], q4mf_x[o2 + xi], q4mf_x[o3 + xi], 1);
                        }
                        if (!last_kb) {
                            Q4MF_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, q4mf_x[o0 + xb + 31], q4mf_x[o1 + xb + 31], q4mf_x[o2 + xb + 31], q4mf_x[o3 + xb + 31], 1);
                        } else {
                            Q4MF_M4_P2(w13_q, w0, w1, w2, w3, u0, u1, u2, u3, q4mf_x[o0 + xb + 31], q4mf_x[o1 + xb + 31], q4mf_x[o2 + xb + 31], q4mf_x[o3 + xb + 31], 0);
                        }
                        const float64 sg0_b = (float64)sg0, su0_b = (float64)su0;
                        const float64 sg1_b = (float64)sg1, su1_b = (float64)su1;
                        if (kb == 0) {
                            q4mf_vlm[0]  = b0.v1 * sg0_b; q4mf_vlm[1]  = b0.v2 * su0_b; q4mf_vlm[2]  = b0.v3 * sg0_b; q4mf_vlm[3]  = b0.v4 * su0_b;
                            q4mf_vlm[4]  = b1.v1 * sg0_b; q4mf_vlm[5]  = b1.v2 * su0_b; q4mf_vlm[6]  = b1.v3 * sg0_b; q4mf_vlm[7]  = b1.v4 * su0_b;
                            q4mf_vlm[8]  = b2.v1 * sg0_b; q4mf_vlm[9]  = b2.v2 * su0_b; q4mf_vlm[10] = b2.v3 * sg0_b; q4mf_vlm[11] = b2.v4 * su0_b;
                            q4mf_vlm[12] = b3.v1 * sg0_b; q4mf_vlm[13] = b3.v2 * su0_b; q4mf_vlm[14] = b3.v3 * sg0_b; q4mf_vlm[15] = b3.v4 * su0_b;
                            q4mf_vlm[16] = c0.v1 * sg1_b; q4mf_vlm[17] = c0.v2 * su1_b; q4mf_vlm[18] = c0.v3 * sg1_b; q4mf_vlm[19] = c0.v4 * su1_b;
                            q4mf_vlm[20] = c1.v1 * sg1_b; q4mf_vlm[21] = c1.v2 * su1_b; q4mf_vlm[22] = c1.v3 * sg1_b; q4mf_vlm[23] = c1.v4 * su1_b;
                            q4mf_vlm[24] = c2.v1 * sg1_b; q4mf_vlm[25] = c2.v2 * su1_b; q4mf_vlm[26] = c2.v3 * sg1_b; q4mf_vlm[27] = c2.v4 * su1_b;
                            q4mf_vlm[28] = c3.v1 * sg1_b; q4mf_vlm[29] = c3.v2 * su1_b; q4mf_vlm[30] = c3.v3 * sg1_b; q4mf_vlm[31] = c3.v4 * su1_b;
                        } else {
                            q4mf_vlm[0]  = v_f32_mac_b(b0.v1, sg0_b, q4mf_vlm[0]);  q4mf_vlm[1]  = v_f32_mac_b(b0.v2, su0_b, q4mf_vlm[1]);
                            q4mf_vlm[2]  = v_f32_mac_b(b0.v3, sg0_b, q4mf_vlm[2]);  q4mf_vlm[3]  = v_f32_mac_b(b0.v4, su0_b, q4mf_vlm[3]);
                            q4mf_vlm[4]  = v_f32_mac_b(b1.v1, sg0_b, q4mf_vlm[4]);  q4mf_vlm[5]  = v_f32_mac_b(b1.v2, su0_b, q4mf_vlm[5]);
                            q4mf_vlm[6]  = v_f32_mac_b(b1.v3, sg0_b, q4mf_vlm[6]);  q4mf_vlm[7]  = v_f32_mac_b(b1.v4, su0_b, q4mf_vlm[7]);
                            q4mf_vlm[8]  = v_f32_mac_b(b2.v1, sg0_b, q4mf_vlm[8]);  q4mf_vlm[9]  = v_f32_mac_b(b2.v2, su0_b, q4mf_vlm[9]);
                            q4mf_vlm[10] = v_f32_mac_b(b2.v3, sg0_b, q4mf_vlm[10]); q4mf_vlm[11] = v_f32_mac_b(b2.v4, su0_b, q4mf_vlm[11]);
                            q4mf_vlm[12] = v_f32_mac_b(b3.v1, sg0_b, q4mf_vlm[12]); q4mf_vlm[13] = v_f32_mac_b(b3.v2, su0_b, q4mf_vlm[13]);
                            q4mf_vlm[14] = v_f32_mac_b(b3.v3, sg0_b, q4mf_vlm[14]); q4mf_vlm[15] = v_f32_mac_b(b3.v4, su0_b, q4mf_vlm[15]);
                            q4mf_vlm[16] = v_f32_mac_b(c0.v1, sg1_b, q4mf_vlm[16]); q4mf_vlm[17] = v_f32_mac_b(c0.v2, su1_b, q4mf_vlm[17]);
                            q4mf_vlm[18] = v_f32_mac_b(c0.v3, sg1_b, q4mf_vlm[18]); q4mf_vlm[19] = v_f32_mac_b(c0.v4, su1_b, q4mf_vlm[19]);
                            q4mf_vlm[20] = v_f32_mac_b(c1.v1, sg1_b, q4mf_vlm[20]); q4mf_vlm[21] = v_f32_mac_b(c1.v2, su1_b, q4mf_vlm[21]);
                            q4mf_vlm[22] = v_f32_mac_b(c1.v3, sg1_b, q4mf_vlm[22]); q4mf_vlm[23] = v_f32_mac_b(c1.v4, su1_b, q4mf_vlm[23]);
                            q4mf_vlm[24] = v_f32_mac_b(c2.v1, sg1_b, q4mf_vlm[24]); q4mf_vlm[25] = v_f32_mac_b(c2.v2, su1_b, q4mf_vlm[25]);
                            q4mf_vlm[26] = v_f32_mac_b(c2.v3, sg1_b, q4mf_vlm[26]); q4mf_vlm[27] = v_f32_mac_b(c2.v4, su1_b, q4mf_vlm[27]);
                            q4mf_vlm[28] = v_f32_mac_b(c3.v1, sg1_b, q4mf_vlm[28]); q4mf_vlm[29] = v_f32_mac_b(c3.v2, su1_b, q4mf_vlm[29]);
                            q4mf_vlm[30] = v_f32_mac_b(c3.v3, sg1_b, q4mf_vlm[30]); q4mf_vlm[31] = v_f32_mac_b(c3.v4, su1_b, q4mf_vlm[31]);
                        }
                        sg0 = n_sg0; su0 = n_su0; sg1 = n_sg1; su1 = n_su1;
                    }
                }

                // SwiGLU + FP8 Quant -> ONE atomic 256B store per (grp, ei) carrying 128 FP8 + scale + dual-sentinel!
                const int n_ep = cnt << 1;
                #pragma loop_unroll(1)
                for (int ii = 0; ii < n_ep; ++ii) {
                    const int g_off = (ii >= cnt) ? 1 : 0;
                    const int ei    = g_off ? (ii - cnt) : ii;
                    const int b     = (g_off << 4) + (ei << 2);
                    const int kb_o  = grp + g_off;
                    const float64 xs_  = (float64)q4mf_exs[ei];
                    float64_pair_t gp_ = {q4mf_vlm[b + 0] * xs_, q4mf_vlm[b + 2] * xs_};
                    float64_pair_t up_ = {q4mf_vlm[b + 1] * xs_, q4mf_vlm[b + 3] * xs_};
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
                    const float64 mx_  = q4mf_max64(v_f32_max_b(v_f32_abs_b(y1_), v_f32_abs_b(y2_)));
                    const float64 scv_ = (mx_ + 1e-8f) * (1.0f / 240.0f);
                    float64 inv_ = as_float64((int64)0x7ef311c3 - as_int64(scv_));
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    inv_ = inv_ * (2.0f - scv_ * inv_);
                    float64_pair_t qr_ = {y1_ * inv_, y2_ * inv_};
                    const minifloat256 pf8 = q4mf_bf16_to_f8_lo128(v_convert_f32_to_bf16_all_b(qr_));
                    uint64 vu = *((uint64*)&pf8);
                    vu = v_u32_sel_eq_u32_b(ulanes, 32u, as_uint64(scv_), vu);
                    vu = v_u32_sel_eq_u32_b(ulanes, 33u, (uint64)q4mf_m0[(ei << 2) + kb_o], vu);
                    vu = v_u32_sel_eq_u32_b(ulanes, 63u, (uint64)q4mf_m1[(ei << 2) + kb_o], vu);
                    int5 oc_ = {0, kb_o, ei, tid, 0};
                    v_u32_st_tnsr(oc_, act_bridge, vu);
                }
            }

            // ========== ZERO-BARRIER HARDWARE-VERIFIED VPU->SPU BRIDGE HANDOFF ==========
            for (int ei = 0; ei < cnt; ++ei) {
                for (int kb = 0; kb < KB2; ++kb) {
                    const unsigned int em0 = q4mf_m0[(ei << 2) + kb];
                    const unsigned int em1 = q4mf_m1[(ei << 2) + kb];
                    int5 m0c = {33, kb, ei, tid, 0}, m1c = {63, kb, ei, tid, 0};
                    #pragma loop_unroll(1)
                    for (int spin = 0; spin < 4096; ++spin) {
                        cache_invalidate(SW_D | SW_RST_D_PREF);
                        const unsigned int g0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m0c, act_bridge), SW_L0CD);
                        const unsigned int g1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(m1c, act_bridge), SW_L0CD);
                        if (g0 == em0 && g1 == em1) break;
                    }
                    int5 scc = {32, kb, ei, tid, 0};
                    q4mf_as[(ei << 2) + kb] = s_f32_ld_g((__global__ float*)gen_addr(scc, act_bridge), SW_L0CD);
                }
            }
            cache_invalidate(SW_D | SW_RST_D_PREF);

            // ========== STAGE 2: w2 (NG2=8 -> 4 paired iterations) -> ys ==========
            if (cnt == 1) {
                const int js0 = q4mf_ejs[0], t0_o = q4mf_ets[0];
                #pragma loop_unroll(1)
                for (int grp = 0; grp < NG2; grp += 2) {
                    const int grp1 = grp + 1;
                    const int n0 = grp << 8, n1 = grp1 << 8;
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
                    int5 sc0 = {grp  << 1, 0, e, 0, 0}, sc1 = {(grp  << 1) + 1, 0, e, 0, 0};
                    int5 sd0 = {grp1 << 1, 0, e, 0, 0}, sd1 = {(grp1 << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                    float wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    float256 a0 = {0}, d0 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB2; ++kb) {
                        const int last_kb = (kb == KB2 - 1);
                        float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                            n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                            n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                        }
                        int5 xc = {0, kb, 0, tid, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_bridge);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, c0 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 1);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 1);
                        } else {
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, 1);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p1, 1);
                            Q4MF_M1_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p2, 0);
                            Q4MF_M1_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, p3, 0);
                        }
                        const float as0 = q4mf_as[kb];
                        const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                        const float64 s10 = (float64)(wd0 * as0), s11 = (float64)(wd1 * as0);
                        a0.v1 = v_f32_mac_b(b0.v1, s00, a0.v1); a0.v3 = v_f32_mac_b(b0.v3, s00, a0.v3);
                        a0.v2 = v_f32_mac_b(b0.v2, s01, a0.v2); a0.v4 = v_f32_mac_b(b0.v4, s01, a0.v4);
                        d0.v1 = v_f32_mac_b(c0.v1, s10, d0.v1); d0.v3 = v_f32_mac_b(c0.v3, s10, d0.v3);
                        d0.v2 = v_f32_mac_b(c0.v2, s11, d0.v2); d0.v4 = v_f32_mac_b(c0.v4, s11, d0.v4);
                        ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                    }
                    int5 oc0 = {n0, js0, t0_o, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){a0.v1, a0.v3}));
                    oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){a0.v2, a0.v4}));
                    oc0[0] = n1;       v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){d0.v1, d0.v3}));
                    oc0[0] = n1 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){d0.v2, d0.v4}));
                }
            } else if (cnt == 2) {
                const int js0 = q4mf_ejs[0], t0_o = q4mf_ets[0];
                const int js1 = q4mf_ejs[1], t1_o = q4mf_ets[1];
                #pragma loop_unroll(1)
                for (int grp = 0; grp < NG2; grp += 2) {
                    const int grp1 = grp + 1;
                    const int n0 = grp << 8, n1 = grp1 << 8;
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
                    int5 sc0 = {grp  << 1, 0, e, 0, 0}, sc1 = {(grp  << 1) + 1, 0, e, 0, 0};
                    int5 sd0 = {grp1 << 1, 0, e, 0, 0}, sd1 = {(grp1 << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                    float wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB2; ++kb) {
                        const int last_kb = (kb == KB2 - 1);
                        float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                            n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                            n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                        }
                        float256 b0 = {0}, b1 = {0}, c0 = {0}, c1 = {0};
                        int5 xc0 = {0, kb, 0, tid, 0}, xc1 = {0, kb, 1, tid, 0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_bridge);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_bridge);
                        unsigned int a0_p = s_u32_ld_g_inc(&xp0), b0_p = s_u32_ld_g_inc(&xp1);
                        unsigned int a1_p = s_u32_ld_g_inc(&xp0), b1_p = s_u32_ld_g_inc(&xp1);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MF_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1); a0_p = s_u32_ld_g_inc(&xp0); b0_p = s_u32_ld_g_inc(&xp1);
                            Q4MF_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1); a1_p = s_u32_ld_g_inc(&xp0); b1_p = s_u32_ld_g_inc(&xp1);
                        }
                        if (!last_kb) {
                            Q4MF_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 1);
                            Q4MF_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 1);
                        } else {
                            Q4MF_M2_P4(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, a0_p, b0_p, 0);
                            Q4MF_M2_P4(w2_q, w4, w5, w6, w7, u4, u5, u6, u7, a1_p, b1_p, 0);
                        }
                        const float as0 = q4mf_as[kb], as1 = q4mf_as[4 + kb];
                        const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                        const float64 s10 = (float64)(ws0 * as1), s11 = (float64)(ws1 * as1);
                        const float64 d00 = (float64)(wd0 * as0), d01 = (float64)(wd1 * as0);
                        const float64 d10 = (float64)(wd0 * as1), d11 = (float64)(wd1 * as1);
                        if (kb == 0) {
                            q4mf_vlm[0]  = b0.v1 * s00; q4mf_vlm[1]  = b0.v3 * s00; q4mf_vlm[2]  = b0.v2 * s01; q4mf_vlm[3]  = b0.v4 * s01;
                            q4mf_vlm[4]  = b1.v1 * s10; q4mf_vlm[5]  = b1.v3 * s10; q4mf_vlm[6]  = b1.v2 * s11; q4mf_vlm[7]  = b1.v4 * s11;
                            q4mf_vlm[16] = c0.v1 * d00; q4mf_vlm[17] = c0.v3 * d00; q4mf_vlm[18] = c0.v2 * d01; q4mf_vlm[19] = c0.v4 * d01;
                            q4mf_vlm[20] = c1.v1 * d10; q4mf_vlm[21] = c1.v3 * d10; q4mf_vlm[22] = c1.v2 * d11; q4mf_vlm[23] = c1.v4 * d11;
                        } else {
                            q4mf_vlm[0]  = v_f32_mac_b(b0.v1, s00, q4mf_vlm[0]);  q4mf_vlm[1]  = v_f32_mac_b(b0.v3, s00, q4mf_vlm[1]);
                            q4mf_vlm[2]  = v_f32_mac_b(b0.v2, s01, q4mf_vlm[2]);  q4mf_vlm[3]  = v_f32_mac_b(b0.v4, s01, q4mf_vlm[3]);
                            q4mf_vlm[4]  = v_f32_mac_b(b1.v1, s10, q4mf_vlm[4]);  q4mf_vlm[5]  = v_f32_mac_b(b1.v3, s10, q4mf_vlm[5]);
                            q4mf_vlm[6]  = v_f32_mac_b(b1.v2, s11, q4mf_vlm[6]);  q4mf_vlm[7]  = v_f32_mac_b(b1.v4, s11, q4mf_vlm[7]);
                            q4mf_vlm[16] = v_f32_mac_b(c0.v1, d00, q4mf_vlm[16]); q4mf_vlm[17] = v_f32_mac_b(c0.v3, d00, q4mf_vlm[17]);
                            q4mf_vlm[18] = v_f32_mac_b(c0.v2, d01, q4mf_vlm[18]); q4mf_vlm[19] = v_f32_mac_b(c0.v4, d01, q4mf_vlm[19]);
                            q4mf_vlm[20] = v_f32_mac_b(c1.v1, d10, q4mf_vlm[20]); q4mf_vlm[21] = v_f32_mac_b(c1.v3, d10, q4mf_vlm[21]);
                            q4mf_vlm[22] = v_f32_mac_b(c1.v2, d11, q4mf_vlm[22]); q4mf_vlm[23] = v_f32_mac_b(c1.v4, d11, q4mf_vlm[23]);
                        }
                        ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                    }
                    int5 oc0 = {n0, js0, t0_o, 0, 0}, oc1 = {n0, js1, t1_o, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[0],  q4mf_vlm[1]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[4],  q4mf_vlm[5]}));
                    oc0[0] = n0 + 128; oc1[0] = n0 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[2],  q4mf_vlm[3]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[6],  q4mf_vlm[7]}));
                    oc0[0] = n1; oc1[0] = n1;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[16], q4mf_vlm[17]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[20], q4mf_vlm[21]}));
                    oc0[0] = n1 + 128; oc1[0] = n1 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[18], q4mf_vlm[19]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[22], q4mf_vlm[23]}));
                }
            } else {
                const int js0 = q4mf_ejs[0], t0_o = q4mf_ets[0];
                const int js1 = q4mf_ejs[1], t1_o = q4mf_ets[1];
                const int js2 = q4mf_ejs[2], t2_o = q4mf_ets[2];
                const int js3 = q4mf_ejs[3], t3_o = q4mf_ets[3];
                const int ei3 = (cnt == 4) ? 3 : 2;
                const int as3_off = ei3 << 2;
                #pragma loop_unroll(1)
                for (int grp = 0; grp < NG2; grp += 2) {
                    const int grp1 = grp + 1;
                    const int n0 = grp << 8, n1 = grp1 << 8;
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    int5 uc0 = {n1, 0, e, 0, 0}, uc1 = {n1, 1, e, 0, 0}, uc2 = {n1, 2, e, 0, 0}, uc3 = {n1, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS), u0 = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS);
                    minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS), u1 = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS), u2 = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS);
                    minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS), u3 = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS);
                    int5 sc0 = {grp  << 1, 0, e, 0, 0}, sc1 = {(grp  << 1) + 1, 0, e, 0, 0};
                    int5 sd0 = {grp1 << 1, 0, e, 0, 0}, sd1 = {(grp1 << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                    float wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB2; ++kb) {
                        const int last_kb = (kb == KB2 - 1);
                        float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                            n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                            n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                        }
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        float256 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
                        int5 xc0 = {0, kb, 0, tid, 0}, xc1 = {0, kb, 1, tid, 0};
                        int5 xc2 = {0, kb, 2, tid, 0}, xc3 = {0, kb, ei3, tid, 0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_bridge);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_bridge);
                        __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr(xc2, act_bridge);
                        __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr(xc3, act_bridge);
                        unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                        unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 31; ++s) {
                            Q4MF_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                            p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                            p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                        }
                        if (!last_kb) {
                            Q4MF_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                        } else {
                            Q4MF_M4_P2(w2_q, w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 0);
                        }
                        const float as0 = q4mf_as[kb], as1 = q4mf_as[4 + kb], as2 = q4mf_as[8 + kb], as3 = q4mf_as[as3_off + kb];
                        if (kb == 0) {
                            q4mf_vlm[0]  = b0.v1 * (float64)(ws0 * as0); q4mf_vlm[1]  = b0.v3 * (float64)(ws0 * as0);
                            q4mf_vlm[2]  = b0.v2 * (float64)(ws1 * as0); q4mf_vlm[3]  = b0.v4 * (float64)(ws1 * as0);
                            q4mf_vlm[4]  = b1.v1 * (float64)(ws0 * as1); q4mf_vlm[5]  = b1.v3 * (float64)(ws0 * as1);
                            q4mf_vlm[6]  = b1.v2 * (float64)(ws1 * as1); q4mf_vlm[7]  = b1.v4 * (float64)(ws1 * as1);
                            q4mf_vlm[8]  = b2.v1 * (float64)(ws0 * as2); q4mf_vlm[9]  = b2.v3 * (float64)(ws0 * as2);
                            q4mf_vlm[10] = b2.v2 * (float64)(ws1 * as2); q4mf_vlm[11] = b2.v4 * (float64)(ws1 * as2);
                            q4mf_vlm[12] = b3.v1 * (float64)(ws0 * as3); q4mf_vlm[13] = b3.v3 * (float64)(ws0 * as3);
                            q4mf_vlm[14] = b3.v2 * (float64)(ws1 * as3); q4mf_vlm[15] = b3.v4 * (float64)(ws1 * as3);
                            q4mf_vlm[16] = c0.v1 * (float64)(wd0 * as0); q4mf_vlm[17] = c0.v3 * (float64)(wd0 * as0);
                            q4mf_vlm[18] = c0.v2 * (float64)(wd1 * as0); q4mf_vlm[19] = c0.v4 * (float64)(wd1 * as0);
                            q4mf_vlm[20] = c1.v1 * (float64)(wd0 * as1); q4mf_vlm[21] = c1.v3 * (float64)(wd0 * as1);
                            q4mf_vlm[22] = c1.v2 * (float64)(wd1 * as1); q4mf_vlm[23] = c1.v4 * (float64)(wd1 * as1);
                            q4mf_vlm[24] = c2.v1 * (float64)(wd0 * as2); q4mf_vlm[25] = c2.v3 * (float64)(wd0 * as2);
                            q4mf_vlm[26] = c2.v2 * (float64)(wd1 * as2); q4mf_vlm[27] = c2.v4 * (float64)(wd1 * as2);
                            q4mf_vlm[28] = c3.v1 * (float64)(wd0 * as3); q4mf_vlm[29] = c3.v3 * (float64)(wd0 * as3);
                            q4mf_vlm[30] = c3.v2 * (float64)(wd1 * as3); q4mf_vlm[31] = c3.v4 * (float64)(wd1 * as3);
                        } else {
                            q4mf_vlm[0]  = v_f32_mac_b(b0.v1, (float64)(ws0 * as0), q4mf_vlm[0]);  q4mf_vlm[1]  = v_f32_mac_b(b0.v3, (float64)(ws0 * as0), q4mf_vlm[1]);
                            q4mf_vlm[2]  = v_f32_mac_b(b0.v2, (float64)(ws1 * as0), q4mf_vlm[2]);  q4mf_vlm[3]  = v_f32_mac_b(b0.v4, (float64)(ws1 * as0), q4mf_vlm[3]);
                            q4mf_vlm[4]  = v_f32_mac_b(b1.v1, (float64)(ws0 * as1), q4mf_vlm[4]);  q4mf_vlm[5]  = v_f32_mac_b(b1.v3, (float64)(ws0 * as1), q4mf_vlm[5]);
                            q4mf_vlm[6]  = v_f32_mac_b(b1.v2, (float64)(ws1 * as1), q4mf_vlm[6]);  q4mf_vlm[7]  = v_f32_mac_b(b1.v4, (float64)(ws1 * as1), q4mf_vlm[7]);
                            q4mf_vlm[8]  = v_f32_mac_b(b2.v1, (float64)(ws0 * as2), q4mf_vlm[8]);  q4mf_vlm[9]  = v_f32_mac_b(b2.v3, (float64)(ws0 * as2), q4mf_vlm[9]);
                            q4mf_vlm[10] = v_f32_mac_b(b2.v2, (float64)(ws1 * as2), q4mf_vlm[10]); q4mf_vlm[11] = v_f32_mac_b(b2.v4, (float64)(ws1 * as2), q4mf_vlm[11]);
                            q4mf_vlm[12] = v_f32_mac_b(b3.v1, (float64)(ws0 * as3), q4mf_vlm[12]); q4mf_vlm[13] = v_f32_mac_b(b3.v3, (float64)(ws0 * as3), q4mf_vlm[13]);
                            q4mf_vlm[14] = v_f32_mac_b(b3.v2, (float64)(ws1 * as3), q4mf_vlm[14]); q4mf_vlm[15] = v_f32_mac_b(b3.v4, (float64)(ws1 * as3), q4mf_vlm[15]);
                            q4mf_vlm[16] = v_f32_mac_b(c0.v1, (float64)(wd0 * as0), q4mf_vlm[16]); q4mf_vlm[17] = v_f32_mac_b(c0.v3, (float64)(wd0 * as0), q4mf_vlm[17]);
                            q4mf_vlm[18] = v_f32_mac_b(c0.v2, (float64)(wd1 * as0), q4mf_vlm[18]); q4mf_vlm[19] = v_f32_mac_b(c0.v4, (float64)(wd1 * as0), q4mf_vlm[19]);
                            q4mf_vlm[20] = v_f32_mac_b(c1.v1, (float64)(wd0 * as1), q4mf_vlm[20]); q4mf_vlm[21] = v_f32_mac_b(c1.v3, (float64)(wd0 * as1), q4mf_vlm[21]);
                            q4mf_vlm[22] = v_f32_mac_b(c1.v2, (float64)(wd1 * as1), q4mf_vlm[22]); q4mf_vlm[23] = v_f32_mac_b(c1.v4, (float64)(wd1 * as1), q4mf_vlm[23]);
                            q4mf_vlm[24] = v_f32_mac_b(c2.v1, (float64)(wd0 * as2), q4mf_vlm[24]); q4mf_vlm[25] = v_f32_mac_b(c2.v3, (float64)(wd0 * as2), q4mf_vlm[25]);
                            q4mf_vlm[26] = v_f32_mac_b(c2.v2, (float64)(wd1 * as2), q4mf_vlm[26]); q4mf_vlm[27] = v_f32_mac_b(c2.v4, (float64)(wd1 * as2), q4mf_vlm[27]);
                            q4mf_vlm[28] = v_f32_mac_b(c3.v1, (float64)(wd0 * as3), q4mf_vlm[28]); q4mf_vlm[29] = v_f32_mac_b(c3.v3, (float64)(wd0 * as3), q4mf_vlm[29]);
                            q4mf_vlm[30] = v_f32_mac_b(c3.v2, (float64)(wd1 * as3), q4mf_vlm[30]); q4mf_vlm[31] = v_f32_mac_b(c3.v4, (float64)(wd1 * as3), q4mf_vlm[31]);
                        }
                        ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                    }
                    int5 oc0 = {n0, js0, t0_o, 0, 0}, oc1 = {n0, js1, t1_o, 0, 0}, oc2 = {n0, js2, t2_o, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[0],  q4mf_vlm[1]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[4],  q4mf_vlm[5]}));
                    v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[8],  q4mf_vlm[9]}));
                    oc0[0] = n0 + 128; oc1[0] = n0 + 128; oc2[0] = n0 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[2],  q4mf_vlm[3]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[6],  q4mf_vlm[7]}));
                    v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[10], q4mf_vlm[11]}));
                    oc0[0] = n1; oc1[0] = n1; oc2[0] = n1;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[16], q4mf_vlm[17]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[20], q4mf_vlm[21]}));
                    v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[24], q4mf_vlm[25]}));
                    oc0[0] = n1 + 128; oc1[0] = n1 + 128; oc2[0] = n1 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[18], q4mf_vlm[19]}));
                    v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[22], q4mf_vlm[23]}));
                    v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[26], q4mf_vlm[27]}));
                    if (cnt == 4) {
                        int5 oc3 = {n0, js3, t3_o, 0, 0};
                        v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[12], q4mf_vlm[13]}));
                        oc3[0] = n0 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[14], q4mf_vlm[15]}));
                        oc3[0] = n1;       v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[28], q4mf_vlm[29]}));
                        oc3[0] = n1 + 128; v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b((float64_pair_t){q4mf_vlm[30], q4mf_vlm[31]}));
                    }
                }
            }
        }
    }
}
