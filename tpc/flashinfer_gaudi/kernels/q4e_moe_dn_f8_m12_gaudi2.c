// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Unified LPT-Scheduled Per-128-Group FP8 NVFP4 MoE Down (V2: 4-op Shuffle+Ash Unpack + Zero Inner Spills!).
// Pairs with q4e_moe_up_f8_m12_row_gaudi2 V2: folds per-128 act_sc ONCE per group (5x instead of 40x!),
// uses 4-op in-register shuffle.u8 + ash.i8 unpack and separate xc0/xc1 coords (66 pkts m1 / 90 pkts m2, 0 inner spills!).
// Supports BOTH T=8 (MAX_M=8, u_sh=5, c_off=80) and T=16 (MAX_M=16, u_sh=6, c_off=160).
// Index space: [24] (24 TPCs). Params: none.

#define F8D12_SHUF(WW, LUT, LO, HI) do { \
    const uchar256 il_ = (WW) | (uchar256)0x80; \
    const char256  ah_ = v_i8_ash_b(*((char256*)&(WW)), (char)-2, 0); \
    (LO) = v_u8_shuffle_b((LUT), il_, 0, (LUT)); \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

__local__ float64 dm12_tot[8];

void main(tensor act_f8, tensor act_sc, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K      = get_dim_size(w, 1) * 2;
    const int NGK    = K >> 7;
    const int NG     = get_dim_size(w, 0) >> 8;
    const int MAX_M  = get_dim_size(u_tok, 0);
    const int u_sh   = (MAX_M > 8) ? 6 : 5;
    const int k0_m   = (MAX_M > 8) ? 15 : 7;
    const int c_off  = (MAX_M > 8) ? 160 : 80;

    int5 ucnt_c = {c_off, 0, 0, 0, 0};
    const int UC = s_i32_ld_g((__global__ int*)gen_addr(ucnt_c, u_chunks));
    const int total = UC * NG;

    for (int tid = start[0]; tid < end[0]; ++tid)
    for (int wi = tid; wi < total; wi += 24) {
        const int idx_u = wi / NG;
        const int grp   = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_chunks));
        const int u    = code >> u_sh;
        const int k0   = (code >> 2) & k0_m;
        const int cnt  = (code & 3) + 1;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;
        const int n0 = grp << 8;

        if (cnt == 1) {
            const uchar256 lid_ = read_lane_id_1b_b();
            const char256  la_  = v_i8_ash_b(((char256)lid_) << 4, (char)-2, 0);
            const uchar256 lut_f8 = *((uchar256*)&la_) & (uchar256)0x9c;
            int5 tc = {k0, u, 0, 0, 0};
            const int ts0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            const int js0 = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
            int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
            float256 tot0 = {0};
            #pragma loop_unroll(1)
            for (int gk = 0; gk < NGK; ++gk) {
                const int kb0 = gk << 3, r0 = kb0 << 3;
                int5 xc0 = {0, gk, js0, ts0, 0};
                const float64 gs = v_f32_ld_g((__global__ float*)gen_addr(xc0, act_sc));
                wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = kb0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                xc0[0] = 0; minifloat256 xa = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                xc0[0] = 1; minifloat256 xb = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                xc0[0] = 2; minifloat256 xd = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                xc0[0] = 3; minifloat256 xe = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                float256 a0 = {0};

#define D1P(WA, WB, X0, X1, X2, X3, RA, RB, KN, DW, DX, FIRST) do { \
    uchar256 la_, ha_, lb_, hb_; F8D12_SHUF((WA), lut_f8, la_, ha_); F8D12_SHUF((WB), lut_f8, lb_, hb_); \
    if (DW) { wc[1] = (RA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); wc[1] = (RB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    if (FIRST) { b0a = v_f8_mul_acc32_b(*((minifloat256*)&la_), (X0), 0); b0b = v_f8_mul_acc32_b(*((minifloat256*)&ha_), (X1), 0); } \
    else       { b0a = v_f8_mac_acc32_b(*((minifloat256*)&la_), (X0), b0a, 0); b0b = v_f8_mac_acc32_b(*((minifloat256*)&ha_), (X1), b0b, 0); } \
    if (DX) { xc0[0] = (KN) + 0; (X0) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); xc0[0] = (KN) + 1; (X1) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
    b0a = v_f8_mac_acc32_b(*((minifloat256*)&lb_), (X2), b0a, 0); b0b = v_f8_mac_acc32_b(*((minifloat256*)&hb_), (X3), b0b, 0); \
    if (DX) { xc0[0] = (KN) + 2; (X2) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); xc0[0] = (KN) + 3; (X3) = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); } \
} while (0)

                #pragma loop_unroll(1)
                for (int lb = 0; lb < 7; ++lb) {
                    const int r = r0 + (lb << 3), kl = lb << 4;
                    float256 b0a, b0b;
                    D1P(w0, w1, xa, xb, xd, xe, r + 4,  r + 5,  kl + 4,  1, 1, 1);
                    D1P(w2, w3, xa, xb, xd, xe, r + 6,  r + 7,  kl + 8,  1, 1, 0);
                    D1P(w0, w1, xa, xb, xd, xe, r + 8,  r + 9,  kl + 12, 1, 1, 0);
                    const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                    bc[1] = kb0 + lb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                    D1P(w2, w3, xa, xb, xd, xe, r + 10, r + 11, kl + 16, 1, 1, 0);
                    a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1, a0.v1);
                    a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2, a0.v2);
                    a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3, a0.v3);
                    a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4, a0.v4);
                }
                {
                    const int r = r0 + 56, kl = 112;
                    float256 b0a, b0b;
                    D1P(w0, w1, xa, xb, xd, xe, r + 4, r + 5, kl + 4,  1, 1, 1);
                    D1P(w2, w3, xa, xb, xd, xe, r + 6, r + 7, kl + 8,  1, 1, 0);
                    D1P(w0, w1, xa, xb, xd, xe, 0,     0,     kl + 12, 0, 1, 0);
                    const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                    D1P(w2, w3, xa, xb, xd, xe, 0,     0,     0,       0, 0, 0);
                    a0.v1 = v_f32_mac_b(b0a.v1 + b0b.v1, sc.v1, a0.v1);
                    a0.v2 = v_f32_mac_b(b0a.v2 + b0b.v2, sc.v2, a0.v2);
                    a0.v3 = v_f32_mac_b(b0a.v3 + b0b.v3, sc.v3, a0.v3);
                    a0.v4 = v_f32_mac_b(b0a.v4 + b0b.v4, sc.v4, a0.v4);
                }
#undef D1P
                tot0.v1 = v_f32_mac_b(a0.v1, gs, tot0.v1);
                tot0.v2 = v_f32_mac_b(a0.v2, gs, tot0.v2);
                tot0.v3 = v_f32_mac_b(a0.v3, gs, tot0.v3);
                tot0.v4 = v_f32_mac_b(a0.v4, gs, tot0.v4);
            }
            int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            float64_pair_t ra = {tot0.v1 * sd, tot0.v3 * sd}, rb = {tot0.v2 * sd, tot0.v4 * sd};
            int5 oc = {n0, js0, ts0, 0, 0};
            v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
        } else {
            const uchar256 lid_ = read_lane_id_1b_b();
            const char256  la_  = v_i8_ash_b(((char256)lid_) << 4, (char)-2, 0);
            const uchar256 lut_f8 = *((uchar256*)&la_) & (uchar256)0x9c;
            int5 tc0 = {k0, u, 0, 0, 0}, tc1 = {k0 + 1, u, 0, 0, 0};
            const int t0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_tok));
            const int j0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, u_slot));
            const int t1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_tok));
            const int j1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, u_slot));
            int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
            const float64 z64 = 0.0f;
            for (int i = 0; i < 8; ++i) dm12_tot[i] = z64;
            #pragma loop_unroll(1)
            for (int gk = 0; gk < NGK; ++gk) {
                const int kb0 = gk << 3, r0 = kb0 << 3;
                int5 xc0 = {0, gk, j0, t0, 0}, xc1 = {0, gk, j1, t1, 0};
                wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = kb0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8));
                minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8));
                float256 a0 = {0}, a1 = {0};

#define D2S(WW, RN, KHI, KN, DW, DX, FIRST) do { \
    const uchar256 il_ = (WW) | (uchar256)0x80; \
    const uchar256 lo_ = v_u8_shuffle_b(lut_f8, il_, 0, lut_f8); \
    if (FIRST) { b0 = v_f8_mul_acc32_b(*((minifloat256*)&lo_), x0, 0); b1 = v_f8_mul_acc32_b(*((minifloat256*)&lo_), x1, 0); } \
    else       { b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0, b0, 0); b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1, b1, 0); } \
    xc0[0] = (KHI); x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); \
    xc1[0] = (KHI); x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); \
    const char256 ah_ = v_i8_ash_b(*((char256*)&(WW)), (char)-2, 0); \
    if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
    const uchar256 hi_ = *((uchar256*)&ah_) & (uchar256)0x9c; \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0, b0, 0); b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1, b1, 0); \
    if (DX) { xc0[0] = (KN); x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, act_f8)); xc1[0] = (KN); x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, act_f8)); } \
} while (0)

                #pragma loop_unroll(1)
                for (int lb = 0; lb < 7; ++lb) {
                    const int r = r0 + (lb << 3), kl = lb << 4;
                    float256 b0, b1;
                    D2S(w0, r + 2, kl + 1,  kl + 2,  1, 1, 1); D2S(w1, r + 3, kl + 3,  kl + 4,  1, 1, 0);
                    D2S(w0, r + 4, kl + 5,  kl + 6,  1, 1, 0); D2S(w1, r + 5, kl + 7,  kl + 8,  1, 1, 0);
                    D2S(w0, r + 6, kl + 9,  kl + 10, 1, 1, 0); D2S(w1, r + 7, kl + 11, kl + 12, 1, 1, 0);
                    D2S(w0, r + 8, kl + 13, kl + 14, 1, 1, 0); D2S(w1, r + 9, kl + 15, kl + 16, 1, 1, 0);
                    const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                    bc[1] = kb0 + lb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
                    a0.v1 = v_f32_mac_b(b0.v1, sc.v1, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, sc.v1, a1.v1);
                    a0.v2 = v_f32_mac_b(b0.v2, sc.v2, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, sc.v2, a1.v2);
                    a0.v3 = v_f32_mac_b(b0.v3, sc.v3, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, sc.v3, a1.v3);
                    a0.v4 = v_f32_mac_b(b0.v4, sc.v4, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, sc.v4, a1.v4);
                }
                {
                    const int r = r0 + 56, kl = 112;
                    float256 b0, b1;
                    D2S(w0, r + 2, kl + 1,  kl + 2,  1, 1, 1); D2S(w1, r + 3, kl + 3,  kl + 4,  1, 1, 0);
                    D2S(w0, r + 4, kl + 5,  kl + 6,  1, 1, 0); D2S(w1, r + 5, kl + 7,  kl + 8,  1, 1, 0);
                    D2S(w0, r + 6, kl + 9,  kl + 10, 1, 1, 0); D2S(w1, r + 7, kl + 11, kl + 12, 1, 1, 0);
                    D2S(w0, 0,     kl + 13, kl + 14, 0, 1, 0); D2S(w1, 0,     kl + 15, 0,       0, 0, 0);
                    const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
                    a0.v1 = v_f32_mac_b(b0.v1, sc.v1, a0.v1); a1.v1 = v_f32_mac_b(b1.v1, sc.v1, a1.v1);
                    a0.v2 = v_f32_mac_b(b0.v2, sc.v2, a0.v2); a1.v2 = v_f32_mac_b(b1.v2, sc.v2, a1.v2);
                    a0.v3 = v_f32_mac_b(b0.v3, sc.v3, a0.v3); a1.v3 = v_f32_mac_b(b1.v3, sc.v3, a1.v3);
                    a0.v4 = v_f32_mac_b(b0.v4, sc.v4, a0.v4); a1.v4 = v_f32_mac_b(b1.v4, sc.v4, a1.v4);
                }
#undef D2S
                xc0[0] = 0; xc1[0] = 0;
                const float64 s0 = v_f32_ld_g((__global__ float*)gen_addr(xc0, act_sc));
                const float64 s1 = v_f32_ld_g((__global__ float*)gen_addr(xc1, act_sc));
                dm12_tot[0] = v_f32_mac_b(a0.v1, s0, dm12_tot[0]); dm12_tot[4] = v_f32_mac_b(a1.v1, s1, dm12_tot[4]);
                dm12_tot[1] = v_f32_mac_b(a0.v2, s0, dm12_tot[1]); dm12_tot[5] = v_f32_mac_b(a1.v2, s1, dm12_tot[5]);
                dm12_tot[2] = v_f32_mac_b(a0.v3, s0, dm12_tot[2]); dm12_tot[6] = v_f32_mac_b(a1.v3, s1, dm12_tot[6]);
                dm12_tot[3] = v_f32_mac_b(a0.v4, s0, dm12_tot[3]); dm12_tot[7] = v_f32_mac_b(a1.v4, s1, dm12_tot[7]);
            }
            int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
            float64_pair_t r0a = {dm12_tot[0] * sd, dm12_tot[2] * sd}, r0b = {dm12_tot[1] * sd, dm12_tot[3] * sd};
            int5 oc0 = {n0, j0, t0, 0, 0}; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0a));
            oc0[0] = n0 + 128; v_bf16_st_tnsr(oc0, ys, v_convert_f32_to_bf16_all_b(r0b));
            float64_pair_t r1a = {dm12_tot[4] * sd, dm12_tot[6] * sd}, r1b = {dm12_tot[5] * sd, dm12_tot[7] * sd};
            int5 oc1 = {n0, j1, t1, 0, 0}; v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1a));
            oc1[0] = n0 + 128; v_bf16_st_tnsr(oc1, ys, v_convert_f32_to_bf16_all_b(r1b));
        }
    }
}
