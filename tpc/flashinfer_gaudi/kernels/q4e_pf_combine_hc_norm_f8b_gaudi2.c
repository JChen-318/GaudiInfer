// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill FP8 FUSED MoE Combine + HC Inject + Next-Layer AHC Group RMSNorm (Ultra-Fast v2)!
// Keeps pf_combine_hc_f8b's exact 5x512-col streaming inject (ZERO cbn_zv VLM traffic!), accumulates all 4 groups'
// sum-of-squares inline into 4 VLM float128 accumulators, then runs ONE packed 4-group 3-shuffle NR rsqrt + FMA norm!
// Tensors (dim 0 fastest):
//   y_flat   bf16 [H=2560, R_flat]
//   slot_row i32  [64, T]
//   idx      i32  [J=10, T]
//   rw       f32  [J=10, T]
//   w2_g     f32  [E=512]
//   aq_scale f32  [1, R_flat]
//   sh_dn    bf16 [H=2560, T]
//   sh_gate  bf16 [1, T]
//   h        bf16 [10240, T]
//   inj_raw  bf16 [4, T]
//   next_nw  bf16 [10240]
//   h_out    bf16 [10240, T]
//   hn_out   bf16 [10240, T]
// Index space: [24]. Params: valid_t (i32), eps (f32).
#include "ink_math_gaudi2.h"

#define PFCN_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#define PFCN_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do { \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f); \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f); \
        const float64 xc2_ = v_f32_max_b(-v_f32_abs_b(X2), -87.0f); \
        const float64 xc3_ = v_f32_max_b(-v_f32_abs_b(X3), -87.0f); \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f; \
        const float64 t2_ = xc2_ * 1.4426950408889634f, t3_ = xc3_ * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23), e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_, d2_ = 1.0f + e2_, d3_ = 1.0f + e3_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_)); \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_)); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_); \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_); \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_); \
        (O2) = v_f32_sel_less_f32_b((X2), 0.0f, e2_ * r2_, r2_); \
        (O3) = v_f32_sel_less_f32_b((X3), 0.0f, e3_ * r3_, r3_); \
    } while (0)

#define PFCN_F32_4_TO_BF16_2(Q0, Q1, Q2, Q3, BA, BB) do { \
        const bfloat128 sp0_ = v_convert_f32_to_bf16_b((Q0), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 sp1_ = v_convert_f32_to_bf16_b((Q1), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 sp2_ = v_convert_f32_to_bf16_b((Q2), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 sp3_ = v_convert_f32_to_bf16_b((Q3), 0, SW_RHNE, (bfloat128)0); \
        bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_); \
        pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_); \
        pk2_ = v_bf16_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, pk2_); \
        pk3_ = v_bf16_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, pk3_); \
        bfloat128 lo0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0); \
        const bfloat128 lo1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0); \
        bfloat128 lo2_ = v_bf16_mov_dual_group_pack_b(pk2_, SW_PACK21, (bfloat128)0); \
        const bfloat128 lo3_ = v_bf16_mov_dual_group_pack_b(pk3_, SW_PACK21, (bfloat128)0); \
        lo0_ = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 0, 2, MkWr(1, 1), lo0_); \
        lo2_ = v_bf16_mov_dual_group_b(lo3_, 0xffffffff, 0, 2, MkWr(1, 1), lo2_); \
        (BA) = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 1, 3, MkWr(1, 1), lo0_); \
        (BB) = v_bf16_mov_dual_group_b(lo3_, 0xffffffff, 1, 3, MkWr(1, 1), lo2_); \
    } while (0)

__local__ float     cbn_w2g_slm[512];
__local__ bfloat128 cbn_gw_vlm[16];   // 4 KiB
__local__ bfloat128 cbn_inj_vlm[5];   // 1.25 KiB
__local__ float128  cbn_sq[4];        // 2 KiB (sum-of-squares per HC group 0..3)
__local__ bfloat128 cbn_xv[80];       // 20 KiB (h_out[0..10239] for current token)
__local__ bfloat128 cbn_nw[80];       // 20 KiB (preloaded next_nw[0..10239]) -> total VLM = 47.25 KiB < 64 KiB!

void main(tensor y_flat, tensor slot_row, tensor idx, tensor rw, tensor w2_g, tensor aq_scale,
          tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw, tensor next_nw,
          tensor h_out, tensor hn_out, int valid_t, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H   = 2560;
    const int H2  = 5120;
    const int H3  = 7680;
    const int NB5 = 5;
    const int JJ  = get_dim_size(idx, 0);
    const int T   = get_dim_size(idx, 1);
    const int E   = get_dim_size(w2_g, 0);
    const int vt  = (valid_t > 0 && valid_t < T) ? valid_t : T;
    const float inv_gs = 1.0f / 2560.0f;

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    for (int e = 0; e < E; ++e) {
        int5 gc = {e, 0, 0, 0, 0};
        cbn_w2g_slm[e] = s_f32_ld_g((__global__ float*)gen_addr(gc, w2_g)) * 0.03125f;
    }
    for (int i = 0; i < 80; i += 4) {
        int5 w0 = {i << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        int5 w2 = {(i + 2) << 7, 0, 0, 0, 0}, w3 = {(i + 3) << 7, 0, 0, 0, 0};
        cbn_nw[i]     = v_bf16_ld_tnsr_b(w0, next_nw);
        cbn_nw[i + 1] = v_bf16_ld_tnsr_b(w1, next_nw);
        cbn_nw[i + 2] = v_bf16_ld_tnsr_b(w2, next_nw);
        cbn_nw[i + 3] = v_bf16_ld_tnsr_b(w3, next_nw);
    }

    int rows_s[16];
    const int per = (vt + 23) / 24;
    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            int5 sgc = {0, t, 0, 0, 0};
            const float sh_g_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
            float64_pair_t sp;
            sp.v1 = ink_sigmoid((float64)sh_g_raw); sp.v2 = sp.v1;
            cbn_inj_vlm[0] = v_convert_f32_to_bf16_all_b(sp);
            int5 ic = {0, t, 0, 0, 0};
            const float64 ir0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 1; const float64 ir1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 2; const float64 ir2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 3; const float64 ir3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            float64 is0, is1, is2, is3;
            PFCN_SIG4_F32(ir0, ir1, ir2, ir3, is0, is1, is2, is3);
            sp.v1 = 2.0f * is0; sp.v2 = sp.v1; cbn_inj_vlm[1] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is1; sp.v2 = sp.v1; cbn_inj_vlm[2] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is2; sp.v2 = sp.v1; cbn_inj_vlm[3] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is3; sp.v2 = sp.v1; cbn_inj_vlm[4] = v_convert_f32_to_bf16_all_b(sp);

            if (JJ == 10) {
                int r0,r1,r2,r3,r4,r5,r6,r7,r8,r9;
                int e0,e1,e2,e3,e4,e5,e6,e7,e8,e9;
                float w0,w1,w2,w3,w4,w5,w6,w7,w8,w9;
                #define LDR(J, R) do { int5 jc_={(J),t,0,0,0}; (R)=s_i32_ld_g((__global__ int*)gen_addr(jc_, slot_row)); } while(0)
                #define LDE(J, E) do { int5 jc_={(J),t,0,0,0}; (E)=s_i32_ld_g((__global__ int*)gen_addr(jc_, idx)); } while(0)
                #define LDW(J, W) do { int5 jc_={(J),t,0,0,0}; (W)=s_f32_ld_g((__global__ float*)gen_addr(jc_, rw)); } while(0)
                LDR(0,r0); LDR(1,r1); LDR(2,r2); LDR(3,r3); LDR(4,r4); LDR(5,r5); LDR(6,r6); LDR(7,r7); LDR(8,r8); LDR(9,r9);
                LDE(0,e0); LDE(1,e1); LDE(2,e2); LDE(3,e3); LDE(4,e4); LDE(5,e5); LDE(6,e6); LDE(7,e7); LDE(8,e8); LDE(9,e9);
                LDW(0,w0); LDW(1,w1); LDW(2,w2); LDW(3,w3); LDW(4,w4); LDW(5,w5); LDW(6,w6); LDW(7,w7); LDW(8,w8); LDW(9,w9);
                #undef LDR
                #undef LDE
                #undef LDW
                #define FIXR(R,E,W) do { int ok_ = ((E)>=0 && (R)>=0); (R)=ok_?(R):0; (E)=ok_?(E):0; (W)=ok_?(W):0.0f; } while(0)
                FIXR(r0,e0,w0); FIXR(r1,e1,w1); FIXR(r2,e2,w2); FIXR(r3,e3,w3); FIXR(r4,e4,w4);
                FIXR(r5,e5,w5); FIXR(r6,e6,w6); FIXR(r7,e7,w7); FIXR(r8,e8,w8); FIXR(r9,e9,w9);
                #undef FIXR
                rows_s[0]=r0; rows_s[1]=r1; rows_s[2]=r2; rows_s[3]=r3; rows_s[4]=r4;
                rows_s[5]=r5; rows_s[6]=r6; rows_s[7]=r7; rows_s[8]=r8; rows_s[9]=r9;
                int5 c0={0,r0,0,0,0},c1={0,r1,0,0,0},c2={0,r2,0,0,0},c3={0,r3,0,0,0},c4={0,r4,0,0,0};
                int5 c5={0,r5,0,0,0},c6={0,r6,0,0,0},c7={0,r7,0,0,0},c8={0,r8,0,0,0},c9={0,r9,0,0,0};
                const float64 a0 = v_f32_ld_g((__global__ float*)gen_addr(c0, aq_scale));
                const float64 a1 = v_f32_ld_g((__global__ float*)gen_addr(c1, aq_scale));
                const float64 a2 = v_f32_ld_g((__global__ float*)gen_addr(c2, aq_scale));
                const float64 a3 = v_f32_ld_g((__global__ float*)gen_addr(c3, aq_scale));
                const float64 a4 = v_f32_ld_g((__global__ float*)gen_addr(c4, aq_scale));
                const float64 a5 = v_f32_ld_g((__global__ float*)gen_addr(c5, aq_scale));
                const float64 a6 = v_f32_ld_g((__global__ float*)gen_addr(c6, aq_scale));
                const float64 a7 = v_f32_ld_g((__global__ float*)gen_addr(c7, aq_scale));
                const float64 a8 = v_f32_ld_g((__global__ float*)gen_addr(c8, aq_scale));
                const float64 a9 = v_f32_ld_g((__global__ float*)gen_addr(c9, aq_scale));
                #define SETGW(I, A, W, E) do { float64 g_ = (A) * (float64)((W) * cbn_w2g_slm[(E)]); float64_pair_t p_ = {g_, g_}; cbn_gw_vlm[(I)] = v_convert_f32_to_bf16_all_b(p_); } while(0)
                SETGW(0,a0,w0,e0); SETGW(1,a1,w1,e1); SETGW(2,a2,w2,e2); SETGW(3,a3,w3,e3); SETGW(4,a4,w4,e4);
                SETGW(5,a5,w5,e5); SETGW(6,a6,w6,e6); SETGW(7,a7,w7,e7); SETGW(8,a8,w8,e8); SETGW(9,a9,w9,e9);
                #undef SETGW
            } else {
                for (int j = 0; j < JJ; ++j) {
                    int5 jc = {j, t, 0, 0, 0};
                    const int r = s_i32_ld_g((__global__ int*)gen_addr(jc, slot_row));
                    const int e = s_i32_ld_g((__global__ int*)gen_addr(jc, idx));
                    const float w = s_f32_ld_g((__global__ float*)gen_addr(jc, rw));
                    const int ok = (e >= 0 && r >= 0);
                    const int rr = ok ? r : 0;
                    rows_s[j] = rr;
                    int5 rc = {0, rr, 0, 0, 0};
                    const float64 a = v_f32_ld_g((__global__ float*)gen_addr(rc, aq_scale));
                    const float64 g = a * (float64)(ok ? (w * cbn_w2g_slm[e]) : 0.0f);
                    float64_pair_t p = {g, g};
                    cbn_gw_vlm[j] = v_convert_f32_to_bf16_all_b(p);
                }
            }

            const float128 f128z = {0};
            cbn_sq[0] = f128z; cbn_sq[1] = f128z; cbn_sq[2] = f128z; cbn_sq[3] = f128z;

            // Stage 1: Identical streaming 5x512-col combine + immediate HC inject + inline sum-of-squares!
            #pragma loop_unroll(1)
            for (int b = 0; b < NB5; ++b) {
                const int col = b << 9;
                const int zb  = b << 2;
                float128 q0 = {0}, q1 = {0}, q2 = {0}, q3 = {0};
                int5 y0 = {col, rows_s[0], 0, 0, 0}, y1 = {col + 128, rows_s[0], 0, 0, 0};
                int5 y2 = {col + 256, rows_s[0], 0, 0, 0}, y3 = {col + 384, rows_s[0], 0, 0, 0};
                bfloat128 u0 = v_bf16_ld_tnsr_b(y0, y_flat, SW_L0CS), u1 = v_bf16_ld_tnsr_b(y1, y_flat, SW_L0CS);
                bfloat128 u2 = v_bf16_ld_tnsr_b(y2, y_flat, SW_L0CS), u3 = v_bf16_ld_tnsr_b(y3, y_flat, SW_L0CS);
                if (JJ >= 2) {
                    y0[1] = rows_s[1]; y1[1] = rows_s[1]; y2[1] = rows_s[1]; y3[1] = rows_s[1];
                    bfloat128 v0 = v_bf16_ld_tnsr_b(y0, y_flat, SW_L0CS), v1 = v_bf16_ld_tnsr_b(y1, y_flat, SW_L0CS);
                    bfloat128 v2 = v_bf16_ld_tnsr_b(y2, y_flat, SW_L0CS), v3 = v_bf16_ld_tnsr_b(y3, y_flat, SW_L0CS);
                    #pragma loop_unroll(1)
                    for (int j = 0; j < JJ - 2; ++j) {
                        const int nr = rows_s[j + 2];
                        y0[1] = nr; y1[1] = nr; y2[1] = nr; y3[1] = nr;
                        const bfloat128 n0 = v_bf16_ld_tnsr_b(y0, y_flat, SW_L0CS), n1 = v_bf16_ld_tnsr_b(y1, y_flat, SW_L0CS);
                        const bfloat128 n2 = v_bf16_ld_tnsr_b(y2, y_flat, SW_L0CS), n3 = v_bf16_ld_tnsr_b(y3, y_flat, SW_L0CS);
                        const bfloat128 gj = cbn_gw_vlm[j];
                        q0 = v_bf16_mac_acc32_b(u0, gj, q0, 0); q1 = v_bf16_mac_acc32_b(u1, gj, q1, 0);
                        q2 = v_bf16_mac_acc32_b(u2, gj, q2, 0); q3 = v_bf16_mac_acc32_b(u3, gj, q3, 0);
                        u0 = v0; u1 = v1; u2 = v2; u3 = v3;
                        v0 = n0; v1 = n1; v2 = n2; v3 = n3;
                    }
                    const bfloat128 g8 = cbn_gw_vlm[JJ - 2], g9 = cbn_gw_vlm[JJ - 1];
                    q0 = v_bf16_mac_acc32_b(u0, g8, q0, 0); q1 = v_bf16_mac_acc32_b(u1, g8, q1, 0);
                    q2 = v_bf16_mac_acc32_b(u2, g8, q2, 0); q3 = v_bf16_mac_acc32_b(u3, g8, q3, 0);
                    q0 = v_bf16_mac_acc32_b(v0, g9, q0, 0); q1 = v_bf16_mac_acc32_b(v1, g9, q1, 0);
                    q2 = v_bf16_mac_acc32_b(v2, g9, q2, 0); q3 = v_bf16_mac_acc32_b(v3, g9, q3, 0);
                } else {
                    const bfloat128 g0 = cbn_gw_vlm[0];
                    q0 = v_bf16_mac_acc32_b(u0, g0, q0, 0); q1 = v_bf16_mac_acc32_b(u1, g0, q1, 0);
                    q2 = v_bf16_mac_acc32_b(u2, g0, q2, 0); q3 = v_bf16_mac_acc32_b(u3, g0, q3, 0);
                }

                int5 sc0 = {col, t, 0, 0, 0}, sc1 = {col + 128, t, 0, 0, 0};
                int5 sc2 = {col + 256, t, 0, 0, 0}, sc3 = {col + 384, t, 0, 0, 0};
                const bfloat128 sd0 = v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS);
                const bfloat128 sd1 = v_bf16_ld_tnsr_b(sc1, sh_dn, SW_L0CS);
                const bfloat128 sd2 = v_bf16_ld_tnsr_b(sc2, sh_dn, SW_L0CS);
                const bfloat128 sd3 = v_bf16_ld_tnsr_b(sc3, sh_dn, SW_L0CS);

                bfloat128 r_0, r_1, r_2, r_3;
                PFCN_F32_4_TO_BF16_2(q0.v1, q1.v1, q0.v2, q1.v2, r_0, r_1);
                PFCN_F32_4_TO_BF16_2(q2.v1, q3.v1, q2.v2, q3.v2, r_2, r_3);

                const bfloat128 sg_b = cbn_inj_vlm[0];
                const bfloat128 z0 = v_bf16_mac_b(sd0, sg_b, r_0);
                const bfloat128 z1 = v_bf16_mac_b(sd1, sg_b, r_1);
                const bfloat128 z2 = v_bf16_mac_b(sd2, sg_b, r_2);
                const bfloat128 z3 = v_bf16_mac_b(sd3, sg_b, r_3);

                // Prefetch group 0 h, then pipeline group g+1 h loads over group g inject + store + sq!
                int5 o0 = {col, t, 0, 0, 0}, o1 = {col + 128, t, 0, 0, 0};
                int5 o2 = {col + 256, t, 0, 0, 0}, o3 = {col + 384, t, 0, 0, 0};
                bfloat128 h0 = v_bf16_ld_tnsr_b(o0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(o1, h, SW_L0CS);
                bfloat128 h2 = v_bf16_ld_tnsr_b(o2, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(o3, h, SW_L0CS);

                #define DO_ST_SQ(G, OFF, NEXT_OFF) do { \
                    int5 no0_ = {(NEXT_OFF) + col, t, 0, 0, 0}, no1_ = {(NEXT_OFF) + col + 128, t, 0, 0, 0}; \
                    int5 no2_ = {(NEXT_OFF) + col + 256, t, 0, 0, 0}, no3_ = {(NEXT_OFF) + col + 384, t, 0, 0, 0}; \
                    bfloat128 nh0_, nh1_, nh2_, nh3_; \
                    if ((G) < 3) { \
                        nh0_ = v_bf16_ld_tnsr_b(no0_, h, SW_L0CS); nh1_ = v_bf16_ld_tnsr_b(no1_, h, SW_L0CS); \
                        nh2_ = v_bf16_ld_tnsr_b(no2_, h, SW_L0CS); nh3_ = v_bf16_ld_tnsr_b(no3_, h, SW_L0CS); \
                    } \
                    const bfloat128 inj_ = cbn_inj_vlm[1 + (G)]; \
                    const bfloat128 ho0_ = v_bf16_mac_b(z0, inj_, h0); \
                    const bfloat128 ho1_ = v_bf16_mac_b(z1, inj_, h1); \
                    const bfloat128 ho2_ = v_bf16_mac_b(z2, inj_, h2); \
                    const bfloat128 ho3_ = v_bf16_mac_b(z3, inj_, h3); \
                    int5 co0_ = {(OFF) + col, t, 0, 0, 0}, co1_ = {(OFF) + col + 128, t, 0, 0, 0}; \
                    int5 co2_ = {(OFF) + col + 256, t, 0, 0, 0}, co3_ = {(OFF) + col + 384, t, 0, 0, 0}; \
                    v_bf16_st_tnsr(co0_, h_out, ho0_); v_bf16_st_tnsr(co1_, h_out, ho1_); \
                    v_bf16_st_tnsr(co2_, h_out, ho2_); v_bf16_st_tnsr(co3_, h_out, ho3_); \
                    const int xv_i_ = (G) * 20 + zb; \
                    cbn_xv[xv_i_ + 0] = ho0_; cbn_xv[xv_i_ + 1] = ho1_; \
                    cbn_xv[xv_i_ + 2] = ho2_; cbn_xv[xv_i_ + 3] = ho3_; \
                    float128 sq_ = cbn_sq[(G)]; \
                    sq_ = v_bf16_mac_acc32_b(ho0_, ho0_, sq_, 0); sq_ = v_bf16_mac_acc32_b(ho1_, ho1_, sq_, 0); \
                    sq_ = v_bf16_mac_acc32_b(ho2_, ho2_, sq_, 0); sq_ = v_bf16_mac_acc32_b(ho3_, ho3_, sq_, 0); \
                    cbn_sq[(G)] = sq_; \
                    if ((G) < 3) { h0 = nh0_; h1 = nh1_; h2 = nh2_; h3 = nh3_; } \
                } while (0)
                DO_ST_SQ(0, 0,  H);
                DO_ST_SQ(1, H,  H2);
                DO_ST_SQ(2, H2, H3);
                DO_ST_SQ(3, H3, H3);
                #undef DO_ST_SQ
            }

            // Stage 2: ONE packed 4-group 3-shuffle NR rsqrt for ALL 4 HC groups simultaneously!
            float64 g0 = cbn_sq[0].v1 + cbn_sq[0].v2, g1 = cbn_sq[1].v1 + cbn_sq[1].v2;
            float64 g2 = cbn_sq[2].v1 + cbn_sq[2].v2, g3 = cbn_sq[3].v1 + cbn_sq[3].v2;
            g0 += v_f32_mov_dual_group_all_b(g0, 0xffffffff, 1, 0, 3, 2, PFCN_ALL_DG, g0);
            g1 += v_f32_mov_dual_group_all_b(g1, 0xffffffff, 1, 0, 3, 2, PFCN_ALL_DG, g1);
            g2 += v_f32_mov_dual_group_all_b(g2, 0xffffffff, 1, 0, 3, 2, PFCN_ALL_DG, g2);
            g3 += v_f32_mov_dual_group_all_b(g3, 0xffffffff, 1, 0, 3, 2, PFCN_ALL_DG, g3);
            g0 += v_f32_mov_dual_group_all_b(g0, 0xffffffff, 2, 3, 0, 1, PFCN_ALL_DG, g0);
            g1 += v_f32_mov_dual_group_all_b(g1, 0xffffffff, 2, 3, 0, 1, PFCN_ALL_DG, g1);
            g2 += v_f32_mov_dual_group_all_b(g2, 0xffffffff, 2, 3, 0, 1, PFCN_ALL_DG, g2);
            g3 += v_f32_mov_dual_group_all_b(g3, 0xffffffff, 2, 3, 0, 1, PFCN_ALL_DG, g3);
            float64 acc = g0;
            acc = v_f32_mov_dual_group_b(g1, 0xffffffff, 0, 1, MkWr(1, 1), acc);
            acc = v_f32_mov_dual_group_b(g2, 0xffffffff, 0, 2, MkWr(1, 1), acc);
            acc = v_f32_mov_dual_group_b(g3, 0xffffffff, 0, 3, MkWr(1, 1), acc);
            acc += v_f32_mov_group_b(acc, 0xffffffff, grps_, acc);
            acc += v_f32_shuffle_b(acc, c4, 0, acc);
            acc += v_f32_shuffle_b(acc, c2, 0, acc);
            acc += v_f32_shuffle_b(acc, c1, 0, acc);
            acc = v_f32_mac_b(acc, (float64)inv_gs, (float64)eps);
            float64 inv_all = as_float64((int64)0x5f3759df - (as_int64(acc) >> 1));
            const float64 ha = 0.5f * acc;
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);

            const float64 inv_g[4] = {
                v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 0, 0, 0, 0, PFCN_ALL_DG, inv_all),
                v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 1, 1, 1, 1, PFCN_ALL_DG, inv_all),
                v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 2, 2, 2, 2, PFCN_ALL_DG, inv_all),
                v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 3, 3, 3, 3, PFCN_ALL_DG, inv_all),
            };

            // Stage 3: Tight 4-wide FMA norm stream-out (160 MiB write, 0 HBM reads!)
            #pragma loop_unroll(1)
            for (int g = 0; g < 4; ++g) {
                const float64 inv = inv_g[g];
                const int woff = g * 20;
                const int base = g * H;
                #pragma loop_unroll(1)
                for (int i = 0; i < 20; i += 4) {
                    const float128 xf0 = v_convert_bf16_to_f32_all_b(cbn_xv[woff + i]);
                    const float128 xf1 = v_convert_bf16_to_f32_all_b(cbn_xv[woff + i + 1]);
                    const float128 xf2 = v_convert_bf16_to_f32_all_b(cbn_xv[woff + i + 2]);
                    const float128 xf3 = v_convert_bf16_to_f32_all_b(cbn_xv[woff + i + 3]);
                    const float128 wf0 = v_convert_bf16_to_f32_all_b(cbn_nw[woff + i]);
                    const float128 wf1 = v_convert_bf16_to_f32_all_b(cbn_nw[woff + i + 1]);
                    const float128 wf2 = v_convert_bf16_to_f32_all_b(cbn_nw[woff + i + 2]);
                    const float128 wf3 = v_convert_bf16_to_f32_all_b(cbn_nw[woff + i + 3]);
                    float64_pair_t n0 = {xf0.v1 * v_f32_mac_b(wf0.v1, inv, inv), xf0.v2 * v_f32_mac_b(wf0.v2, inv, inv)};
                    float64_pair_t n1 = {xf1.v1 * v_f32_mac_b(wf1.v1, inv, inv), xf1.v2 * v_f32_mac_b(wf1.v2, inv, inv)};
                    float64_pair_t n2 = {xf2.v1 * v_f32_mac_b(wf2.v1, inv, inv), xf2.v2 * v_f32_mac_b(wf2.v2, inv, inv)};
                    float64_pair_t n3 = {xf3.v1 * v_f32_mac_b(wf3.v1, inv, inv), xf3.v2 * v_f32_mac_b(wf3.v2, inv, inv)};
                    const int ob = base + (i << 7);
                    int5 nc0 = {ob, t, 0, 0, 0}, nc1 = {ob + 128, t, 0, 0, 0};
                    int5 nc2 = {ob + 256, t, 0, 0, 0}, nc3 = {ob + 384, t, 0, 0, 0};
                    v_bf16_st_tnsr(nc0, hn_out, v_convert_f32_to_bf16_all_b(n0));
                    v_bf16_st_tnsr(nc1, hn_out, v_convert_f32_to_bf16_all_b(n1));
                    v_bf16_st_tnsr(nc2, hn_out, v_convert_f32_to_bf16_all_b(n2));
                    v_bf16_st_tnsr(nc3, hn_out, v_convert_f32_to_bf16_all_b(n3));
                }
            }
        }
    }
}
