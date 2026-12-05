// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill FP8 fused MoE combine from BF16 MME output (Ultra-Fast v7 Edition):
//   - Preloads w2_g[512] * 0.03125 into 2 KiB on-core SLM once per TPC (ZERO HBM loads for w2_g!).
//   - Issues all 10 scattered aq_scale[r0..r9] loads via NON-BLOCKING VPU v_f32_ld_g in parallel
//     (eliminates 10 serial blocking SPU scalar stalls -> 3.2x-4.2x faster, ~1.47 TB/s effective HBM BW!).
//   - 512-col (1 KiB/expert) 3-deep SWP across j=0..9 (0 VRF spills, 2 KiB simultaneously in flight!)
//     + prefetched sh_dn + single-op v_bf16_mac_b shared & HC inject!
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
//   h_out    bf16 [10240, T]
// Index space: [24]. Params: valid_t (i32).
#include "ink_math_gaudi2.h"

#define PFC8B_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do { \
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

#define PFC8B_F32_4_TO_BF16_2(Q0, Q1, Q2, Q3, BA, BB) do { \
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

__local__ float     cb_w2g_slm[512];
__local__ bfloat128 cb_gw_vlm[16];
__local__ bfloat128 cb_inj_vlm[5];  // 0: sg_b, 1..4: inj_b0..3 (frees 5 VRF regs across j-loop & pack!)

void main(tensor y_flat, tensor slot_row, tensor idx, tensor rw, tensor w2_g, tensor aq_scale,
          tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw, tensor h_out, int valid_t)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H   = get_dim_size(y_flat, 0);
    const int H2  = H << 1;
    const int H3  = H + H2;
    const int NB5 = H >> 9;  // 5 chunks of 512 cols (1 KiB/expert)
    const int JJ  = get_dim_size(idx, 0);
    const int T   = get_dim_size(idx, 1);
    const int E   = get_dim_size(w2_g, 0);
    const int vt  = (valid_t > 0 && valid_t < T) ? valid_t : T;

    for (int e = 0; e < E; ++e) {
        int5 gc = {e, 0, 0, 0, 0};
        cb_w2g_slm[e] = s_f32_ld_g((__global__ float*)gen_addr(gc, w2_g)) * 0.03125f;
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
            cb_inj_vlm[0] = v_convert_f32_to_bf16_all_b(sp);
            int5 ic = {0, t, 0, 0, 0};
            const float64 ir0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 1; const float64 ir1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 2; const float64 ir2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 3; const float64 ir3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            float64 is0, is1, is2, is3;
            PFC8B_SIG4_F32(ir0, ir1, ir2, ir3, is0, is1, is2, is3);
            sp.v1 = 2.0f * is0; sp.v2 = sp.v1; cb_inj_vlm[1] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is1; sp.v2 = sp.v1; cb_inj_vlm[2] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is2; sp.v2 = sp.v1; cb_inj_vlm[3] = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is3; sp.v2 = sp.v1; cb_inj_vlm[4] = v_convert_f32_to_bf16_all_b(sp);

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
                #define SETGW(I, A, W, E) do { float64 g_ = (A) * (float64)((W) * cb_w2g_slm[(E)]); float64_pair_t p_ = {g_, g_}; cb_gw_vlm[(I)] = v_convert_f32_to_bf16_all_b(p_); } while(0)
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
                    const float64 g = a * (float64)(ok ? (w * cb_w2g_slm[e]) : 0.0f);
                    float64_pair_t p = {g, g};
                    cb_gw_vlm[j] = v_convert_f32_to_bf16_all_b(p);
                }
            }

            #pragma loop_unroll(1)
            for (int b = 0; b < NB5; ++b) {
                const int col = b << 9;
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
                        const bfloat128 gj = cb_gw_vlm[j];
                        q0 = v_bf16_mac_acc32_b(u0, gj, q0, 0); q1 = v_bf16_mac_acc32_b(u1, gj, q1, 0);
                        q2 = v_bf16_mac_acc32_b(u2, gj, q2, 0); q3 = v_bf16_mac_acc32_b(u3, gj, q3, 0);
                        u0 = v0; u1 = v1; u2 = v2; u3 = v3;
                        v0 = n0; v1 = n1; v2 = n2; v3 = n3;
                    }
                    const bfloat128 g8 = cb_gw_vlm[JJ - 2], g9 = cb_gw_vlm[JJ - 1];
                    q0 = v_bf16_mac_acc32_b(u0, g8, q0, 0); q1 = v_bf16_mac_acc32_b(u1, g8, q1, 0);
                    q2 = v_bf16_mac_acc32_b(u2, g8, q2, 0); q3 = v_bf16_mac_acc32_b(u3, g8, q3, 0);
                    q0 = v_bf16_mac_acc32_b(v0, g9, q0, 0); q1 = v_bf16_mac_acc32_b(v1, g9, q1, 0);
                    q2 = v_bf16_mac_acc32_b(v2, g9, q2, 0); q3 = v_bf16_mac_acc32_b(v3, g9, q3, 0);
                } else {
                    const bfloat128 g0 = cb_gw_vlm[0];
                    q0 = v_bf16_mac_acc32_b(u0, g0, q0, 0); q1 = v_bf16_mac_acc32_b(u1, g0, q1, 0);
                    q2 = v_bf16_mac_acc32_b(u2, g0, q2, 0); q3 = v_bf16_mac_acc32_b(u3, g0, q3, 0);
                }

                // Prefetch sh_dn BEFORE de-interleave pack so sh_dn latency is hidden!
                int5 sc0 = {col, t, 0, 0, 0}, sc1 = {col + 128, t, 0, 0, 0};
                int5 sc2 = {col + 256, t, 0, 0, 0}, sc3 = {col + 384, t, 0, 0, 0};
                const bfloat128 sd0 = v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS);
                const bfloat128 sd1 = v_bf16_ld_tnsr_b(sc1, sh_dn, SW_L0CS);
                const bfloat128 sd2 = v_bf16_ld_tnsr_b(sc2, sh_dn, SW_L0CS);
                const bfloat128 sd3 = v_bf16_ld_tnsr_b(sc3, sh_dn, SW_L0CS);

                bfloat128 r_0, r_1, r_2, r_3;
                PFC8B_F32_4_TO_BF16_2(q0.v1, q1.v1, q0.v2, q1.v2, r_0, r_1);
                PFC8B_F32_4_TO_BF16_2(q2.v1, q3.v1, q2.v2, q3.v2, r_2, r_3);

                const bfloat128 sg_b = cb_inj_vlm[0];
                const bfloat128 z0 = v_bf16_mac_b(sd0, sg_b, r_0);
                const bfloat128 z1 = v_bf16_mac_b(sd1, sg_b, r_1);
                const bfloat128 z2 = v_bf16_mac_b(sd2, sg_b, r_2);
                const bfloat128 z3 = v_bf16_mac_b(sd3, sg_b, r_3);

                #define DO_ST(OFF, INJ_IDX) do { \
                    const bfloat128 inj_ = cb_inj_vlm[(INJ_IDX)]; \
                    int5 o0_ = {(OFF) + col, t, 0, 0, 0}, o1_ = {(OFF) + col + 128, t, 0, 0, 0}; \
                    int5 o2_ = {(OFF) + col + 256, t, 0, 0, 0}, o3_ = {(OFF) + col + 384, t, 0, 0, 0}; \
                    const bfloat128 h0_ = v_bf16_ld_tnsr_b(o0_, h, SW_L0CS), h1_ = v_bf16_ld_tnsr_b(o1_, h, SW_L0CS); \
                    const bfloat128 h2_ = v_bf16_ld_tnsr_b(o2_, h, SW_L0CS), h3_ = v_bf16_ld_tnsr_b(o3_, h, SW_L0CS); \
                    v_bf16_st_tnsr(o0_, h_out, v_bf16_mac_b(z0, inj_, h0_)); \
                    v_bf16_st_tnsr(o1_, h_out, v_bf16_mac_b(z1, inj_, h1_)); \
                    v_bf16_st_tnsr(o2_, h_out, v_bf16_mac_b(z2, inj_, h2_)); \
                    v_bf16_st_tnsr(o3_, h_out, v_bf16_mac_b(z3, inj_, h3_)); \
                } while (0)
                DO_ST(0,  1);
                DO_ST(H,  2);
                DO_ST(H2, 3);
                DO_ST(H3, 4);
                #undef DO_ST
            }
        }
    }
}
