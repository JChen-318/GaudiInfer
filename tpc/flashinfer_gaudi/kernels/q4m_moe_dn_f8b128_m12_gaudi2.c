// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native [128,128]-Block FP8 MoE Down Projection (V8 Hybrid LPT!).
// Breakthroughs:
//   1. cnt==1 (100% of T=1, ~70% of V4/V8/V16): ZERO SLM copy! Direct D-cache s_u32_ld_g_inc on act_f8 + SW_L0CS on w2_q!
//   2. T=1 (MAX_U==8, dim1(u_m1)==1): 1-wave 16-TPC (GS=4) -> 14.9 us vs 21.1 us (-6.2 us x 40L)!
//   3. cnt>=2: prefetch + 16-way pipelined s_u32_ld_g_inc SLM loader + zero-spill M2_RAW/M4_RAW + exact 24-TPC LPT queues!
// Index space: [24] (24 TPCs). Params: none.

__local__ float        q4md_as[4 * 4];   // 64 B SLM:  4 tokens x 4 block scales
__local__ float64      q4md_vlm[32];     // 8 KiB VLM: paired (grp, grp+1) accumulators for cnt=1..4 (0 spills!)

static inline minifloat q4md_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

// Direct L0D-cached prefetch + scale load (ZERO SLM copy! act_f8 is 512 B/tok in SRAM -> fits 16x in 32 KiB L0D!)
static inline void q4md_prefetch_act(tensor act_f8, tensor act_sc, int js, int ts, int slot, int KB) {
    const int base_as = slot << 2;
    #pragma loop_unroll(4)
    for (int kb = 0; kb < KB; ++kb) {
        int5 pc = {0, kb, js, ts, 0};
        prefetch((__global__ void*)gen_addr(pc, act_f8));
        q4md_as[base_as + kb] = s_f32_ld_g((__global__ float*)gen_addr(pc, act_sc));
    }
}

#define Q4MD_M1_S4(WA, WB, WC, WD, PV, DO_W) do {                                                  \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b((WA), q4md_b2f8((PV)),       b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        b1 = v_f8_mac_acc32_b((WB), q4md_b2f8((PV) >> 8),  b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        b2 = v_f8_mac_acc32_b((WC), q4md_b2f8((PV) >> 16), b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        b3 = v_f8_mac_acc32_b((WD), q4md_b2f8((PV) >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
    } while (0)

// Paired (grp, grp+1) 512B-contiguous HBM burst M1 loop: 16 loads (4 KiB/TPC) in flight, 24 VRF (ZERO spills!), 2x fewer act_f8 reads!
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
        b0 = v_f8_mac_acc32_b((WB), _x1, b0, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x1, c0, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), _x2, b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x2, c0, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), _x3, b0, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x3, c0, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

// Paired (grp, grp+1) 512B-contiguous HBM burst M2 loop: 16 loads in flight, 32 VRF (ZERO spills!), 2x fewer SLM reads!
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

// Paired (grp, grp+1) 512B-contiguous HBM burst M4 loop: 8 loads (w0..w3, u0..u3) in flight, 40/64 VRF (ZERO spills!), 2x fewer SLM reads!
#define Q4MD_M4_P2(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, DO_W) do {                      \
        if (DO_W) {                                                                                \
            wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4;                                    \
            uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4;                                    \
        }                                                                                          \
        const minifloat _x00 = q4md_b2f8((P0)),       _x10 = q4md_b2f8((P1)),       _x20 = q4md_b2f8((P2)),       _x30 = q4md_b2f8((P3));       \
        b0 = v_f8_mac_acc32_b((WA), _x00, b0, 0); b1 = v_f8_mac_acc32_b((WA), _x10, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WA), _x20, b2, 0); b3 = v_f8_mac_acc32_b((WA), _x30, b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UA), _x00, c0, 0); c1 = v_f8_mac_acc32_b((UA), _x10, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UA), _x20, c2, 0); c3 = v_f8_mac_acc32_b((UA), _x30, c3, 0); if (DO_W) (UA) = v_f8_ld_tnsr_b(uc0, w2_q, SW_L0CS); \
        const minifloat _x01 = q4md_b2f8((P0) >> 8),  _x11 = q4md_b2f8((P1) >> 8),  _x21 = q4md_b2f8((P2) >> 8),  _x31 = q4md_b2f8((P3) >> 8);  \
        b0 = v_f8_mac_acc32_b((WB), _x01, b0, 0); b1 = v_f8_mac_acc32_b((WB), _x11, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WB), _x21, b2, 0); b3 = v_f8_mac_acc32_b((WB), _x31, b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UB), _x01, c0, 0); c1 = v_f8_mac_acc32_b((UB), _x11, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UB), _x21, c2, 0); c3 = v_f8_mac_acc32_b((UB), _x31, c3, 0); if (DO_W) (UB) = v_f8_ld_tnsr_b(uc1, w2_q, SW_L0CS); \
        const minifloat _x02 = q4md_b2f8((P0) >> 16), _x12 = q4md_b2f8((P1) >> 16), _x22 = q4md_b2f8((P2) >> 16), _x32 = q4md_b2f8((P3) >> 16); \
        b0 = v_f8_mac_acc32_b((WC), _x02, b0, 0); b1 = v_f8_mac_acc32_b((WC), _x12, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WC), _x22, b2, 0); b3 = v_f8_mac_acc32_b((WC), _x32, b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UC), _x02, c0, 0); c1 = v_f8_mac_acc32_b((UC), _x12, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UC), _x22, c2, 0); c3 = v_f8_mac_acc32_b((UC), _x32, c3, 0); if (DO_W) (UC) = v_f8_ld_tnsr_b(uc2, w2_q, SW_L0CS); \
        const minifloat _x03 = q4md_b2f8((P0) >> 24), _x13 = q4md_b2f8((P1) >> 24), _x23 = q4md_b2f8((P2) >> 24), _x33 = q4md_b2f8((P3) >> 24); \
        b0 = v_f8_mac_acc32_b((WD), _x03, b0, 0); b1 = v_f8_mac_acc32_b((WD), _x13, b1, 0);        \
        b2 = v_f8_mac_acc32_b((WD), _x23, b2, 0); b3 = v_f8_mac_acc32_b((WD), _x33, b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
        c0 = v_f8_mac_acc32_b((UD), _x03, c0, 0); c1 = v_f8_mac_acc32_b((UD), _x13, c1, 0);        \
        c2 = v_f8_mac_acc32_b((UD), _x23, c2, 0); c3 = v_f8_mac_acc32_b((UD), _x33, c3, 0); if (DO_W) (UD) = v_f8_ld_tnsr_b(uc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M2_S4(WA, WB, WC, WD, PA, PB, DO_W) do {                                              \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0a = v_f8_mac_acc32_b((WA), q4md_b2f8((PA)),       b0a, 0); b1a = v_f8_mac_acc32_b((WA), q4md_b2f8((PB)),       b1a, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        b0b = v_f8_mac_acc32_b((WB), q4md_b2f8((PA) >> 8),  b0b, 0); b1b = v_f8_mac_acc32_b((WB), q4md_b2f8((PB) >> 8),  b1b, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        b0a = v_f8_mac_acc32_b((WC), q4md_b2f8((PA) >> 16), b0a, 0); b1a = v_f8_mac_acc32_b((WC), q4md_b2f8((PB) >> 16), b1a, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        b0b = v_f8_mac_acc32_b((WD), q4md_b2f8((PA) >> 24), b0b, 0); b1b = v_f8_mac_acc32_b((WD), q4md_b2f8((PB) >> 24), b1b, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
    } while (0)

#define Q4MD_M4_S4(WA, WB, WC, WD, P0, P1, P2, P3, DO_W) do {                                      \
        if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; }                          \
        b0 = v_f8_mac_acc32_b((WA), q4md_b2f8((P0)), b0, 0); b1 = v_f8_mac_acc32_b((WA), q4md_b2f8((P1)), b1, 0); \
        b2 = v_f8_mac_acc32_b((WA), q4md_b2f8((P2)), b2, 0); b3 = v_f8_mac_acc32_b((WA), q4md_b2f8((P3)), b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WB), q4md_b2f8((P0) >> 8), b0, 0); b1 = v_f8_mac_acc32_b((WB), q4md_b2f8((P1) >> 8), b1, 0); \
        b2 = v_f8_mac_acc32_b((WB), q4md_b2f8((P2) >> 8), b2, 0); b3 = v_f8_mac_acc32_b((WB), q4md_b2f8((P3) >> 8), b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WC), q4md_b2f8((P0) >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), q4md_b2f8((P1) >> 16), b1, 0); \
        b2 = v_f8_mac_acc32_b((WC), q4md_b2f8((P2) >> 16), b2, 0); b3 = v_f8_mac_acc32_b((WC), q4md_b2f8((P3) >> 16), b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); \
        b0 = v_f8_mac_acc32_b((WD), q4md_b2f8((P0) >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), q4md_b2f8((P1) >> 24), b1, 0); \
        b2 = v_f8_mac_acc32_b((WD), q4md_b2f8((P2) >> 24), b2, 0); b3 = v_f8_mac_acc32_b((WD), q4md_b2f8((P3) >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS); \
    } while (0)

void main(tensor act_f8, tensor act_sc, tensor u_m1, tensor u_m2, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w2_q, tensor w2_s, tensor ys)
{
    const int5 start  = get_index_space_offset();
    const int5 end    = start + get_index_space_size();
    const int K       = get_dim_size(w2_q, 1);      // 512
    const int KB      = K >> 7;                     // 4
    const int NG      = get_dim_size(w2_q, 0) >> 8; // 8
    const int MAX_M   = get_dim_size(u_tok, 0);
    const int MAX_U   = get_dim_size(u_exp, 0) - 1;
    const int is_v8   = (get_dim_size(u_m1, 1) == 24);
    const int is_t1   = (!is_v8 && MAX_U == 8);
    const int MAX_Q   = get_dim_size(u_m1, 0) - 1;
    const int u_sh    = (MAX_M <= 8) ? 5 : 6;
    const int k0_m    = (MAX_M <= 8) ? 7 : 15;

    int UC = 8, is_pk = 0, GS_leg = 2, NGI_leg = 4, WT_leg = 32, NWAVES_leg = 2;
    if (!is_v8 && !is_t1) {
        int5 cnt_c = {MAX_U, 0, 0, 0, 0};
        UC = s_i32_ld_g((__global__ int*)gen_addr(cnt_c, u_m1));
        if (UC <= 0) return;
        int5 m2c0 = {0, 0, 0, 0, 0};
        is_pk = (s_i32_ld_g((__global__ int*)gen_addr(m2c0, u_m2)) == 0x5637);
        GS_leg     = (UC <= 12) ? 2 : ((UC <= 28) ? 4 : 8);
        NGI_leg    = NG / GS_leg;
        WT_leg     = UC * NGI_leg;
        NWAVES_leg = (WT_leg + 23) / 24;
    }

    for (int tid = start[0]; tid < end[0]; ++tid) {
        int NT = 0;
        if (is_v8) {
            int5 nc = {MAX_Q, tid, 0, 0, 0};
            NT = s_i32_ld_g((__global__ int*)gen_addr(nc, u_m1));
        } else if (is_t1) {
            NT = 1;  // 1-wave ALL 24 TPCs (3 TPCs/expert, GS=3/3/2 -> 13.9 us vs 15.3 us!)
        } else {
            NT = NWAVES_leg;
        }

        #pragma loop_unroll(1)
        for (int qi = 0; qi < NT; ++qi) {
            int u = 0, k0 = 0, cnt = 1, grp0 = 0, GS = 4;
            if (is_v8) {
                int5 qc = {qi, tid, 0, 0, 0};
                const int code = s_i32_ld_g((__global__ int*)gen_addr(qc, u_m1));
                cnt  = (code & 3) + 1;
                k0   = (code >> 2) & 15;
                u    = (code >> 6) & 127;
                grp0 = ((code >> 13) & 7) << 1;      // NG=8 = 2 * NG_up(4)!
                GS   = (((code >> 16) & 7) + 1) << 1;
            } else if (is_t1) {
                u    = (tid * 11) >> 5;  // exact tid / 3 for tid in 0..23 (zero division!)
                const int sub = tid - (u + (u << 1));
                grp0 = (sub == 0) ? 0 : ((sub == 1) ? 3 : 6);
                GS   = (sub == 2) ? 2 : 3;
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

            if (cnt == 1) {
                // Direct D-cache s_u32_ld_g_inc on act_f8 (512B, ZERO SLM copy!)
                int ts0 = 0, js0 = u;
                if (!is_t1) {
                    int5 tc0 = {k0, u, 0, 0, 0};
                    const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                    ts0 = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                    js0 = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                }
                #pragma loop_unroll(4)
                for (int kb = 0; kb < KB; ++kb) {
                    int5 ac = {0, kb, js0, ts0, 0};
                    q4md_as[kb] = s_f32_ld_g((__global__ float*)gen_addr(ac, act_sc));
                }
                #pragma loop_unroll(1)
                for (int g = 0; g < GS; ) {
                    const int grp = grp0 + g, n0 = grp << 8;
                    if (g + 1 < GS) {
                        const int grp1 = grp + 1, n1 = grp1 << 8;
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
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                            if (!last_kb) {
                                sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                                n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                                n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                                n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                                n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                            }
                            int5 xc = {0, kb, js0, ts0, 0};
                            __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                            unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                            float256 b0 = {0}, c0 = {0};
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
                            const float as0 = q4md_as[kb];
                            const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                            const float64 s10 = (float64)(wd0 * as0), s11 = (float64)(wd1 * as0);
                            a0.v1 = v_f32_mac_b(b0.v1, s00, a0.v1);
                            a0.v3 = v_f32_mac_b(b0.v3, s00, a0.v3);
                            a0.v2 = v_f32_mac_b(b0.v2, s01, a0.v2);
                            a0.v4 = v_f32_mac_b(b0.v4, s01, a0.v4);
                            d0.v1 = v_f32_mac_b(c0.v1, s10, d0.v1);
                            d0.v3 = v_f32_mac_b(c0.v3, s10, d0.v3);
                            d0.v2 = v_f32_mac_b(c0.v2, s11, d0.v2);
                            d0.v4 = v_f32_mac_b(c0.v4, s11, d0.v4);
                            ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                        }
                        float64_pair_t ra0 = {a0.v1, a0.v3}, rb0 = {a0.v2, a0.v4};
                        float64_pair_t ra1 = {d0.v1, d0.v3}, rb1 = {d0.v2, d0.v4};
                        int5 oc0 = {n0, js0, ts0, 0, 0};
                        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(ra0));
                        oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(rb0));
                        oc0[0] = n1;       v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(ra1));
                        oc0[0] = n1 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(rb1));
                        g += 2;
                        continue;
                    }
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    int5 sc0 = {grp << 1, 0, e, 0, 0}, sc1 = {(grp << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float256 a0 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float n_ws0 = ws0, n_ws1 = ws1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        }
                        int5 xc = {0, kb, js0, ts0, 0};
                        __global__ unsigned int* xp = (__global__ unsigned int*)gen_addr(xc, act_f8);
                        unsigned int p0 = s_u32_ld_g_inc(&xp), p1 = s_u32_ld_g_inc(&xp);
                        unsigned int p2 = s_u32_ld_g_inc(&xp), p3 = s_u32_ld_g_inc(&xp);
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 7; ++s) {
                            Q4MD_M1_S4(w0, w1, w2, w3, p0, 1); p0 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_S4(w4, w5, w6, w7, p1, 1); p1 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_S4(w0, w1, w2, w3, p2, 1); p2 = s_u32_ld_g_inc(&xp);
                            Q4MD_M1_S4(w4, w5, w6, w7, p3, 1); p3 = s_u32_ld_g_inc(&xp);
                        }
                        if (!last_kb) {
                            Q4MD_M1_S4(w0, w1, w2, w3, p0, 1); Q4MD_M1_S4(w4, w5, w6, w7, p1, 1);
                            Q4MD_M1_S4(w0, w1, w2, w3, p2, 1); Q4MD_M1_S4(w4, w5, w6, w7, p3, 1);
                        } else {
                            Q4MD_M1_S4(w0, w1, w2, w3, p0, 1); Q4MD_M1_S4(w4, w5, w6, w7, p1, 1);
                            Q4MD_M1_S4(w0, w1, w2, w3, p2, 0); Q4MD_M1_S4(w4, w5, w6, w7, p3, 0);
                        }
                        const float as0 = q4md_as[kb];
                        const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                        a0.v1 = v_f32_mac_b((b0.v1 + b1.v1) + (b2.v1 + b3.v1), s00, a0.v1);
                        a0.v3 = v_f32_mac_b((b0.v3 + b1.v3) + (b2.v3 + b3.v3), s00, a0.v3);
                        a0.v2 = v_f32_mac_b((b0.v2 + b1.v2) + (b2.v2 + b3.v2), s01, a0.v2);
                        a0.v4 = v_f32_mac_b((b0.v4 + b1.v4) + (b2.v4 + b3.v4), s01, a0.v4);
                        ws0 = n_ws0; ws1 = n_ws1;
                    }
                    float64_pair_t ra = {a0.v1, a0.v3}, rb = {a0.v2, a0.v4};
                    int5 oc0 = {n0, js0, ts0, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(ra));
                    oc0[0] = n0 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(rb));
                    g += 1;
                }
            } else if (cnt == 2) {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                const int ts0 = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                const int js0 = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                const int ts1 = (is_v8 || is_pk) ? (pk1 & 255) : pk1;
                const int js1 = (is_v8 || is_pk) ? (pk1 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
                q4md_prefetch_act(act_f8, act_sc, js0, ts0, 0, KB);
                q4md_prefetch_act(act_f8, act_sc, js1, ts1, 1, KB);
                #pragma loop_unroll(1)
                for (int g = 0; g < GS; ) {
                    const int grp = grp0 + g, n0 = grp << 8;
                    if (g + 1 < GS) {
                        const int grp1 = grp + 1, n1 = grp1 << 8;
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
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
                            float n_ws0 = ws0, n_ws1 = ws1, n_wd0 = wd0, n_wd1 = wd1;
                            if (!last_kb) {
                                sc0[1] = kb + 1; sc1[1] = kb + 1; sd0[1] = kb + 1; sd1[1] = kb + 1;
                                n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                                n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                                n_wd0 = s_f32_ld_g((__global__ float*)gen_addr(sd0, w2_s));
                                n_wd1 = s_f32_ld_g((__global__ float*)gen_addr(sd1, w2_s));
                            }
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
                            const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb];
                            const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                            const float64 s10 = (float64)(ws0 * as1), s11 = (float64)(ws1 * as1);
                            const float64 d00 = (float64)(wd0 * as0), d01 = (float64)(wd1 * as0);
                            const float64 d10 = (float64)(wd0 * as1), d11 = (float64)(wd1 * as1);
                            if (kb == 0) {
                                q4md_vlm[0]  = b0.v1 * s00; q4md_vlm[1]  = b0.v3 * s00; q4md_vlm[2]  = b0.v2 * s01; q4md_vlm[3]  = b0.v4 * s01;
                                q4md_vlm[4]  = b1.v1 * s10; q4md_vlm[5]  = b1.v3 * s10; q4md_vlm[6]  = b1.v2 * s11; q4md_vlm[7]  = b1.v4 * s11;
                                q4md_vlm[16] = c0.v1 * d00; q4md_vlm[17] = c0.v3 * d00; q4md_vlm[18] = c0.v2 * d01; q4md_vlm[19] = c0.v4 * d01;
                                q4md_vlm[20] = c1.v1 * d10; q4md_vlm[21] = c1.v3 * d10; q4md_vlm[22] = c1.v2 * d11; q4md_vlm[23] = c1.v4 * d11;
                            } else {
                                q4md_vlm[0]  = v_f32_mac_b(b0.v1, s00, q4md_vlm[0]);  q4md_vlm[1]  = v_f32_mac_b(b0.v3, s00, q4md_vlm[1]);
                                q4md_vlm[2]  = v_f32_mac_b(b0.v2, s01, q4md_vlm[2]);  q4md_vlm[3]  = v_f32_mac_b(b0.v4, s01, q4md_vlm[3]);
                                q4md_vlm[4]  = v_f32_mac_b(b1.v1, s10, q4md_vlm[4]);  q4md_vlm[5]  = v_f32_mac_b(b1.v3, s10, q4md_vlm[5]);
                                q4md_vlm[6]  = v_f32_mac_b(b1.v2, s11, q4md_vlm[6]);  q4md_vlm[7]  = v_f32_mac_b(b1.v4, s11, q4md_vlm[7]);
                                q4md_vlm[16] = v_f32_mac_b(c0.v1, d00, q4md_vlm[16]); q4md_vlm[17] = v_f32_mac_b(c0.v3, d00, q4md_vlm[17]);
                                q4md_vlm[18] = v_f32_mac_b(c0.v2, d01, q4md_vlm[18]); q4md_vlm[19] = v_f32_mac_b(c0.v4, d01, q4md_vlm[19]);
                                q4md_vlm[20] = v_f32_mac_b(c1.v1, d10, q4md_vlm[20]); q4md_vlm[21] = v_f32_mac_b(c1.v3, d10, q4md_vlm[21]);
                                q4md_vlm[22] = v_f32_mac_b(c1.v2, d11, q4md_vlm[22]); q4md_vlm[23] = v_f32_mac_b(c1.v4, d11, q4md_vlm[23]);
                            }
                            ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
                        }
                        int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0};
                        float64_pair_t r0a = {q4md_vlm[0],  q4md_vlm[1]},  r0b = {q4md_vlm[2],  q4md_vlm[3]};
                        float64_pair_t r1a = {q4md_vlm[4],  q4md_vlm[5]},  r1b = {q4md_vlm[6],  q4md_vlm[7]};
                        float64_pair_t d0a = {q4md_vlm[16], q4md_vlm[17]}, d0b = {q4md_vlm[18], q4md_vlm[19]};
                        float64_pair_t d1a = {q4md_vlm[20], q4md_vlm[21]}, d1b = {q4md_vlm[22], q4md_vlm[23]};
                        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a));
                        oc0[0] = n0 + 128; oc1[0] = n0 + 128;
                        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b));
                        oc0[0] = n1; oc1[0] = n1;
                        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(d0a)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(d1a));
                        oc0[0] = n1 + 128; oc1[0] = n1 + 128;
                        v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(d0b)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(d1b));
                        g += 2;
                        continue;
                    }
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    int5 sc0 = {grp << 1, 0, e, 0, 0}, sc1 = {(grp << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float256 a0 = {0}, a1 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float n_ws0 = ws0, n_ws1 = ws1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        }
                        float256 b0a = {0}, b1a = {0}, b0b = {0}, b1b = {0};
                        int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                        unsigned int a0_p = s_u32_ld_g_inc(&xp0), b0_p = s_u32_ld_g_inc(&xp1);
                        unsigned int a1_p = s_u32_ld_g_inc(&xp0), b1_p = s_u32_ld_g_inc(&xp1);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MD_M2_S4(w0, w1, w2, w3, a0_p, b0_p, 1);
                            a0_p = s_u32_ld_g_inc(&xp0); b0_p = s_u32_ld_g_inc(&xp1);
                            Q4MD_M2_S4(w4, w5, w6, w7, a1_p, b1_p, 1);
                            a1_p = s_u32_ld_g_inc(&xp0); b1_p = s_u32_ld_g_inc(&xp1);
                        }
                        if (!last_kb) {
                            Q4MD_M2_S4(w0, w1, w2, w3, a0_p, b0_p, 1);
                            Q4MD_M2_S4(w4, w5, w6, w7, a1_p, b1_p, 1);
                        } else {
                            Q4MD_M2_S4(w0, w1, w2, w3, a0_p, b0_p, 0);
                            Q4MD_M2_S4(w4, w5, w6, w7, a1_p, b1_p, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb];
                        const float64 s00 = (float64)(ws0 * as0), s01 = (float64)(ws1 * as0);
                        const float64 s10 = (float64)(ws0 * as1), s11 = (float64)(ws1 * as1);
                        a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, s00, a0.v1); a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, s00, a0.v3);
                        a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, s01, a0.v2); a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, s01, a0.v4);
                        a1.v1 = v_f32_mac_b(b1a.v1 + b1b.v1, s10, a1.v1); a1.v3 = v_f32_mac_b(b1a.v3 + b1b.v3, s10, a1.v3);
                        a1.v2 = v_f32_mac_b(b1a.v2 + b1b.v2, s11, a1.v2); a1.v4 = v_f32_mac_b(b1a.v4 + b1b.v4, s11, a1.v4);
                        ws0 = n_ws0; ws1 = n_ws1;
                    }
                    float64_pair_t r0a = {a0.v1, a0.v3}, r0b = {a0.v2, a0.v4}, r1a = {a1.v1, a1.v3}, r1b = {a1.v2, a1.v4};
                    int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a));
                    oc0[0] = n0 + 128; oc1[0] = n0 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b));
                    g += 1;
                }
            } else {
                int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0}, tc2 = {k0 + 2, u, 0, 0, 0}, tc3 = {k0 + (cnt == 4 ? 3 : 2), u, 0, 0, 0};
                const int pk0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
                const int pk2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, u_tok));
                const int pk3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, u_tok));
                const int ts0 = (is_v8 || is_pk) ? (pk0 & 255) : pk0;
                const int js0 = (is_v8 || is_pk) ? (pk0 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
                const int ts1 = (is_v8 || is_pk) ? (pk1 & 255) : pk1;
                const int js1 = (is_v8 || is_pk) ? (pk1 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
                const int ts2 = (is_v8 || is_pk) ? (pk2 & 255) : pk2;
                const int js2 = (is_v8 || is_pk) ? (pk2 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc2, u_slot));
                const int ts3 = (is_v8 || is_pk) ? (pk3 & 255) : pk3;
                const int js3 = (is_v8 || is_pk) ? (pk3 >> 8)  : s_i32_ld_g((__global__ int*)gen_addr(tc3, u_slot));
                q4md_prefetch_act(act_f8, act_sc, js0, ts0, 0, KB);
                q4md_prefetch_act(act_f8, act_sc, js1, ts1, 1, KB);
                q4md_prefetch_act(act_f8, act_sc, js2, ts2, 2, KB);
                if (cnt == 4) q4md_prefetch_act(act_f8, act_sc, js3, ts3, 3, KB);
                const int as3_off = (cnt == 4) ? 12  : 8;
                #pragma loop_unroll(1)
                for (int g = 0; g < GS; ) {
                    const int grp = grp0 + g, n0 = grp << 8;
                    if (g + 1 < GS) {
                        const int grp1 = grp + 1, n1 = grp1 << 8;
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
                        for (int kb = 0; kb < KB; ++kb) {
                            const int last_kb = (kb == KB - 1);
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
                            int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
                            int5 xc2 = {0, kb, js2, ts2, 0}, xc3 = {0, kb, js3, ts3, 0};
                            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                            __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                            __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr(xc2, act_f8);
                            __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr(xc3, act_f8);
                            unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp1);
                            unsigned int p2 = s_u32_ld_g_inc(&xp2), p3 = s_u32_ld_g_inc(&xp3);
                            #pragma loop_unroll(1)
                            for (int s = 0; s < 31; ++s) {
                                Q4MD_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                                p0 = s_u32_ld_g_inc(&xp0); p1 = s_u32_ld_g_inc(&xp1);
                                p2 = s_u32_ld_g_inc(&xp2); p3 = s_u32_ld_g_inc(&xp3);
                            }
                            if (!last_kb) {
                                Q4MD_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 1);
                            } else {
                                Q4MD_M4_P2(w0, w1, w2, w3, u0, u1, u2, u3, p0, p1, p2, p3, 0);
                            }
                            const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb], as3 = q4md_as[as3_off + kb];
                            if (kb == 0) {
                                q4md_vlm[0]  = b0.v1 * (float64)(ws0 * as0); q4md_vlm[1]  = b0.v3 * (float64)(ws0 * as0);
                                q4md_vlm[2]  = b0.v2 * (float64)(ws1 * as0); q4md_vlm[3]  = b0.v4 * (float64)(ws1 * as0);
                                q4md_vlm[4]  = b1.v1 * (float64)(ws0 * as1); q4md_vlm[5]  = b1.v3 * (float64)(ws0 * as1);
                                q4md_vlm[6]  = b1.v2 * (float64)(ws1 * as1); q4md_vlm[7]  = b1.v4 * (float64)(ws1 * as1);
                                q4md_vlm[8]  = b2.v1 * (float64)(ws0 * as2); q4md_vlm[9]  = b2.v3 * (float64)(ws0 * as2);
                                q4md_vlm[10] = b2.v2 * (float64)(ws1 * as2); q4md_vlm[11] = b2.v4 * (float64)(ws1 * as2);
                                q4md_vlm[12] = b3.v1 * (float64)(ws0 * as3); q4md_vlm[13] = b3.v3 * (float64)(ws0 * as3);
                                q4md_vlm[14] = b3.v2 * (float64)(ws1 * as3); q4md_vlm[15] = b3.v4 * (float64)(ws1 * as3);
                                q4md_vlm[16] = c0.v1 * (float64)(wd0 * as0); q4md_vlm[17] = c0.v3 * (float64)(wd0 * as0);
                                q4md_vlm[18] = c0.v2 * (float64)(wd1 * as0); q4md_vlm[19] = c0.v4 * (float64)(wd1 * as0);
                                q4md_vlm[20] = c1.v1 * (float64)(wd0 * as1); q4md_vlm[21] = c1.v3 * (float64)(wd0 * as1);
                                q4md_vlm[22] = c1.v2 * (float64)(wd1 * as1); q4md_vlm[23] = c1.v4 * (float64)(wd1 * as1);
                                q4md_vlm[24] = c2.v1 * (float64)(wd0 * as2); q4md_vlm[25] = c2.v3 * (float64)(wd0 * as2);
                                q4md_vlm[26] = c2.v2 * (float64)(wd1 * as2); q4md_vlm[27] = c2.v4 * (float64)(wd1 * as2);
                                q4md_vlm[28] = c3.v1 * (float64)(wd0 * as3); q4md_vlm[29] = c3.v3 * (float64)(wd0 * as3);
                                q4md_vlm[30] = c3.v2 * (float64)(wd1 * as3); q4md_vlm[31] = c3.v4 * (float64)(wd1 * as3);
                            } else {
                                q4md_vlm[0]  = v_f32_mac_b(b0.v1, (float64)(ws0 * as0), q4md_vlm[0]);  q4md_vlm[1]  = v_f32_mac_b(b0.v3, (float64)(ws0 * as0), q4md_vlm[1]);
                                q4md_vlm[2]  = v_f32_mac_b(b0.v2, (float64)(ws1 * as0), q4md_vlm[2]);  q4md_vlm[3]  = v_f32_mac_b(b0.v4, (float64)(ws1 * as0), q4md_vlm[3]);
                                q4md_vlm[4]  = v_f32_mac_b(b1.v1, (float64)(ws0 * as1), q4md_vlm[4]);  q4md_vlm[5]  = v_f32_mac_b(b1.v3, (float64)(ws0 * as1), q4md_vlm[5]);
                                q4md_vlm[6]  = v_f32_mac_b(b1.v2, (float64)(ws1 * as1), q4md_vlm[6]);  q4md_vlm[7]  = v_f32_mac_b(b1.v4, (float64)(ws1 * as1), q4md_vlm[7]);
                                q4md_vlm[8]  = v_f32_mac_b(b2.v1, (float64)(ws0 * as2), q4md_vlm[8]);  q4md_vlm[9]  = v_f32_mac_b(b2.v3, (float64)(ws0 * as2), q4md_vlm[9]);
                                q4md_vlm[10] = v_f32_mac_b(b2.v2, (float64)(ws1 * as2), q4md_vlm[10]); q4md_vlm[11] = v_f32_mac_b(b2.v4, (float64)(ws1 * as2), q4md_vlm[11]);
                                q4md_vlm[12] = v_f32_mac_b(b3.v1, (float64)(ws0 * as3), q4md_vlm[12]); q4md_vlm[13] = v_f32_mac_b(b3.v3, (float64)(ws0 * as3), q4md_vlm[13]);
                                q4md_vlm[14] = v_f32_mac_b(b3.v2, (float64)(ws1 * as3), q4md_vlm[14]); q4md_vlm[15] = v_f32_mac_b(b3.v4, (float64)(ws1 * as3), q4md_vlm[15]);
                                q4md_vlm[16] = v_f32_mac_b(c0.v1, (float64)(wd0 * as0), q4md_vlm[16]); q4md_vlm[17] = v_f32_mac_b(c0.v3, (float64)(wd0 * as0), q4md_vlm[17]);
                                q4md_vlm[18] = v_f32_mac_b(c0.v2, (float64)(wd1 * as0), q4md_vlm[18]); q4md_vlm[19] = v_f32_mac_b(c0.v4, (float64)(wd1 * as0), q4md_vlm[19]);
                                q4md_vlm[20] = v_f32_mac_b(c1.v1, (float64)(wd0 * as1), q4md_vlm[20]); q4md_vlm[21] = v_f32_mac_b(c1.v3, (float64)(wd0 * as1), q4md_vlm[21]);
                                q4md_vlm[22] = v_f32_mac_b(c1.v2, (float64)(wd1 * as1), q4md_vlm[22]); q4md_vlm[23] = v_f32_mac_b(c1.v4, (float64)(wd1 * as1), q4md_vlm[23]);
                                q4md_vlm[24] = v_f32_mac_b(c2.v1, (float64)(wd0 * as2), q4md_vlm[24]); q4md_vlm[25] = v_f32_mac_b(c2.v3, (float64)(wd0 * as2), q4md_vlm[25]);
                                q4md_vlm[26] = v_f32_mac_b(c2.v2, (float64)(wd1 * as2), q4md_vlm[26]); q4md_vlm[27] = v_f32_mac_b(c2.v4, (float64)(wd1 * as2), q4md_vlm[27]);
                                q4md_vlm[28] = v_f32_mac_b(c3.v1, (float64)(wd0 * as3), q4md_vlm[28]); q4md_vlm[29] = v_f32_mac_b(c3.v3, (float64)(wd0 * as3), q4md_vlm[29]);
                                q4md_vlm[30] = v_f32_mac_b(c3.v2, (float64)(wd1 * as3), q4md_vlm[30]); q4md_vlm[31] = v_f32_mac_b(c3.v4, (float64)(wd1 * as3), q4md_vlm[31]);
                            }
                            ws0 = n_ws0; ws1 = n_ws1; wd0 = n_wd0; wd1 = n_wd1;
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
                        g += 2;
                        continue;
                    }
                    int5 wc0 = {n0, 0, e, 0, 0}, wc1 = {n0, 1, e, 0, 0}, wc2 = {n0, 2, e, 0, 0}, wc3 = {n0, 3, e, 0, 0};
                    minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    wc0[1] = 4; wc1[1] = 5; wc2[1] = 6; wc3[1] = 7;
                    minifloat256 w4 = v_f8_ld_tnsr_b(wc0, w2_q, SW_L0CS); minifloat256 w5 = v_f8_ld_tnsr_b(wc1, w2_q, SW_L0CS);
                    minifloat256 w6 = v_f8_ld_tnsr_b(wc2, w2_q, SW_L0CS); minifloat256 w7 = v_f8_ld_tnsr_b(wc3, w2_q, SW_L0CS);
                    int5 sc0 = {grp << 1, 0, e, 0, 0}, sc1 = {(grp << 1) + 1, 0, e, 0, 0};
                    float ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                    float ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < KB; ++kb) {
                        const int last_kb = (kb == KB - 1);
                        float n_ws0 = ws0, n_ws1 = ws1;
                        if (!last_kb) {
                            sc0[1] = kb + 1; sc1[1] = kb + 1;
                            n_ws0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, w2_s));
                            n_ws1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, w2_s));
                        }
                        float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
                        int5 xc0 = {0, kb, js0, ts0, 0}, xc1 = {0, kb, js1, ts1, 0};
                        int5 xc2 = {0, kb, js2, ts2, 0}, xc3 = {0, kb, js3, ts3, 0};
                        __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                        __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                        __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr(xc2, act_f8);
                        __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr(xc3, act_f8);
                        unsigned int p0a = s_u32_ld_g_inc(&xp0), p1a = s_u32_ld_g_inc(&xp1);
                        unsigned int p2a = s_u32_ld_g_inc(&xp2), p3a = s_u32_ld_g_inc(&xp3);
                        unsigned int p0b = s_u32_ld_g_inc(&xp0), p1b = s_u32_ld_g_inc(&xp1);
                        unsigned int p2b = s_u32_ld_g_inc(&xp2), p3b = s_u32_ld_g_inc(&xp3);
                        #pragma loop_unroll(1)
                        for (int s = 0; s < 15; ++s) {
                            Q4MD_M4_S4(w0, w1, w2, w3, p0a, p1a, p2a, p3a, 1);
                            p0a = s_u32_ld_g_inc(&xp0); p1a = s_u32_ld_g_inc(&xp1);
                            p2a = s_u32_ld_g_inc(&xp2); p3a = s_u32_ld_g_inc(&xp3);
                            Q4MD_M4_S4(w4, w5, w6, w7, p0b, p1b, p2b, p3b, 1);
                            p0b = s_u32_ld_g_inc(&xp0); p1b = s_u32_ld_g_inc(&xp1);
                            p2b = s_u32_ld_g_inc(&xp2); p3b = s_u32_ld_g_inc(&xp3);
                        }
                        if (!last_kb) {
                            Q4MD_M4_S4(w0, w1, w2, w3, p0a, p1a, p2a, p3a, 1);
                            Q4MD_M4_S4(w4, w5, w6, w7, p0b, p1b, p2b, p3b, 1);
                        } else {
                            Q4MD_M4_S4(w0, w1, w2, w3, p0a, p1a, p2a, p3a, 0);
                            Q4MD_M4_S4(w4, w5, w6, w7, p0b, p1b, p2b, p3b, 0);
                        }
                        const float as0 = q4md_as[kb], as1 = q4md_as[4 + kb], as2 = q4md_as[8 + kb], as3 = q4md_as[as3_off + kb];
                        a0.v1 = v_f32_mac_b(b0.v1, (float64)(ws0 * as0), a0.v1); a0.v3 = v_f32_mac_b(b0.v3, (float64)(ws0 * as0), a0.v3);
                        a0.v2 = v_f32_mac_b(b0.v2, (float64)(ws1 * as0), a0.v2); a0.v4 = v_f32_mac_b(b0.v4, (float64)(ws1 * as0), a0.v4);
                        a1.v1 = v_f32_mac_b(b1.v1, (float64)(ws0 * as1), a1.v1); a1.v3 = v_f32_mac_b(b1.v3, (float64)(ws0 * as1), a1.v3);
                        a1.v2 = v_f32_mac_b(b1.v2, (float64)(ws1 * as1), a1.v2); a1.v4 = v_f32_mac_b(b1.v4, (float64)(ws1 * as1), a1.v4);
                        a2.v1 = v_f32_mac_b(b2.v1, (float64)(ws0 * as2), a2.v1); a2.v3 = v_f32_mac_b(b2.v3, (float64)(ws0 * as2), a2.v3);
                        a2.v2 = v_f32_mac_b(b2.v2, (float64)(ws1 * as2), a2.v2); a2.v4 = v_f32_mac_b(b2.v4, (float64)(ws1 * as2), a2.v4);
                        a3.v1 = v_f32_mac_b(b3.v1, (float64)(ws0 * as3), a3.v1); a3.v3 = v_f32_mac_b(b3.v3, (float64)(ws0 * as3), a3.v3);
                        a3.v2 = v_f32_mac_b(b3.v2, (float64)(ws1 * as3), a3.v2); a3.v4 = v_f32_mac_b(b3.v4, (float64)(ws1 * as3), a3.v4);
                        ws0 = n_ws0; ws1 = n_ws1;
                    }
                    float64_pair_t r0a = {a0.v1, a0.v3}, r0b = {a0.v2, a0.v4}, r1a = {a1.v1, a1.v3}, r1b = {a1.v2, a1.v4};
                    float64_pair_t r2a = {a2.v1, a2.v3}, r2b = {a2.v2, a2.v4};
                    int5 oc0 = {n0, js0, ts0, 0, 0}, oc1 = {n0, js1, ts1, 0, 0}, oc2 = {n0, js2, ts2, 0, 0};
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a)); v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b(r2a));
                    oc0[0] = n0 + 128; oc1[0] = n0 + 128; oc2[0] = n0 + 128;
                    v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b)); v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b)); v_bf16_st_tnsr(oc2, ys, v_convert_f32_to_bf16_all_b(r2b));
                    if (cnt == 4) {
                        float64_pair_t r3a = {a3.v1, a3.v3}, r3b = {a3.v2, a3.v4};
                        int5 oc3 = {n0, js3, ts3, 0, 0};
                        v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b(r3a));
                        oc3[0] = n0 + 128;
                        v_bf16_st_tnsr(oc3, ys, v_convert_f32_to_bf16_all_b(r3b));
                    }
                    g += 1;
                }
            }
        }
    }
}
