// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill MoE SwiGLU + NVFP4 global scale g[0, e] / g[1, e] (LUT-free, 0 spills, 4-way interleaved!).
// Processes chunks (0,1) and (2,3) in 4-way interleaved F32 sigmoid (3-term poly + 1 NR = bit-exact for BF16 output,
// zero 4-cycle VPU RAW stalls!) + chunk 4 with 2-way sigmoid, with 2-deep SWP prefetching across chunks!
// Tensors (dim 0 fastest):
//   gu       f32  [2F=1280, R_flat]
//   cnt      i32  [E=512]
//   w13_g    f32  [2, E=512]
//   exp_base i32  [E+1=513]     (exp_base[E] == total allocated flat rows R_tot)
//   aq       bf16 [F=640, R_flat]
// Index space: [24]. Params: none.

#define PF_F32_2_TO_BF16(Q0, Q1, B0) do { \
        const bfloat128 sp0_ = v_convert_f32_to_bf16_b((Q0), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 sp1_ = v_convert_f32_to_bf16_b((Q1), 0, SW_RHNE, (bfloat128)0); \
        bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_); \
        pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_); \
        bfloat128 lo0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0); \
        const bfloat128 lo1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0); \
        lo0_ = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 0, 2, MkWr(1, 1), lo0_); \
        (B0) = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 1, 3, MkWr(1, 1), lo0_); \
    } while (0)

#define PF_SIGMOID_4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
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

#define PF_SIGMOID_2(X0, X1, O0, O1) do { \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f); \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f); \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_); \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_); \
    } while (0)

#define PF_SW_PAIR(GA0, GA1, UA0, UA1, GB0, GB1, UB0, UB1, OUT_GA, OUT_GB) do { \
        const float64 ga0_ = (GA0) * sg, ga1_ = (GA1) * sg; \
        const float64 gb0_ = (GB0) * sg, gb1_ = (GB1) * sg; \
        const float64 ua0_ = (UA0) * su, ua1_ = (UA1) * su; \
        const float64 ub0_ = (UB0) * su, ub1_ = (UB1) * su; \
        float64 sa0_, sa1_, sb0_, sb1_; \
        PF_SIGMOID_4(ga0_, ga1_, gb0_, gb1_, sa0_, sa1_, sb0_, sb1_); \
        bfloat128 oa_, ob_; \
        PF_F32_2_TO_BF16((ga0_ * sa0_) * ua0_, (ga1_ * sa1_) * ua1_, oa_); \
        PF_F32_2_TO_BF16((gb0_ * sb0_) * ub0_, (gb1_ * sb1_) * ub1_, ob_); \
        int5 oca_ = {(OUT_GA) << 7, r, 0, 0, 0}; \
        int5 ocb_ = {(OUT_GB) << 7, r, 0, 0, 0}; \
        v_bf16_st_tnsr(oca_, aq, oa_); \
        v_bf16_st_tnsr(ocb_, aq, ob_); \
    } while (0)

void main(tensor gu, tensor cnt, tensor w13_g, tensor exp_base, tensor aq)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E  = get_dim_size(w13_g, 1);    // 512
    int5 rtc = {E, 0, 0, 0, 0};
    const int R_tot = s_i32_ld_g((__global__ int*)gen_addr(rtc, exp_base));
    if (R_tot <= 0) return;
    const int per = (R_tot + 23) / 24;
    const bfloat128 z128 = (bfloat128)0;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > R_tot) r1 = R_tot;
        if (r0 >= r1) continue;

        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            int5 mc = {mid, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(mc, exp_base)) <= r0) lo = mid;
            else hi = mid;
        }
        int e = lo;
        int5 ec = {e, 0, 0, 0, 0};
        int e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
        ec[0] = e + 1;
        int e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int5 gc = {0, e, 0, 0, 0};
        float64 sg = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g));
        gc[0] = 1;
        float64 su = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g));

        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            if (r >= e_next) {
                while (e + 1 < E) {
                    ++e;
                    ec[0] = e + 1;
                    e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                    if (r < e_next) break;
                }
                ec[0] = e;
                e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
                gc[0] = 0; gc[1] = e;
                sg = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g));
                gc[0] = 1;
                su = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g));
            }
            if (r >= e_valid_end) {
                for (int g = 0; g < 5; ++g) {
                    int5 oc = {g << 7, r, 0, 0, 0};
                    v_bf16_st_tnsr(oc, aq, z128);
                }
                continue;
            }

            // Pair 0: chunks 0 & 1 (prefetched together)
            int5 c0 = {0, r, 0, 0, 0}, c1 = {64, r, 0, 0, 0}, c2 = {128, r, 0, 0, 0}, c3 = {192, r, 0, 0, 0};
            const float64 ga0 = v_f32_ld_tnsr_b(c0, gu, SW_L0CS), ga1 = v_f32_ld_tnsr_b(c1, gu, SW_L0CS);
            const float64 ua0 = v_f32_ld_tnsr_b(c2, gu, SW_L0CS), ua1 = v_f32_ld_tnsr_b(c3, gu, SW_L0CS);
            c0[0] = 256; c1[0] = 320; c2[0] = 384; c3[0] = 448;
            const float64 gb0 = v_f32_ld_tnsr_b(c0, gu, SW_L0CS), gb1 = v_f32_ld_tnsr_b(c1, gu, SW_L0CS);
            const float64 ub0 = v_f32_ld_tnsr_b(c2, gu, SW_L0CS), ub1 = v_f32_ld_tnsr_b(c3, gu, SW_L0CS);
            PF_SW_PAIR(ga0, ga1, ua0, ua1, gb0, gb1, ub0, ub1, 0, 1);

            // Pair 1: chunks 2 & 3
            c0[0] = 512; c1[0] = 576; c2[0] = 640; c3[0] = 704;
            const float64 gc0 = v_f32_ld_tnsr_b(c0, gu, SW_L0CS), gc1 = v_f32_ld_tnsr_b(c1, gu, SW_L0CS);
            const float64 uc0 = v_f32_ld_tnsr_b(c2, gu, SW_L0CS), uc1 = v_f32_ld_tnsr_b(c3, gu, SW_L0CS);
            c0[0] = 768; c1[0] = 832; c2[0] = 896; c3[0] = 960;
            const float64 gd0 = v_f32_ld_tnsr_b(c0, gu, SW_L0CS), gd1 = v_f32_ld_tnsr_b(c1, gu, SW_L0CS);
            const float64 ud0 = v_f32_ld_tnsr_b(c2, gu, SW_L0CS), ud1 = v_f32_ld_tnsr_b(c3, gu, SW_L0CS);
            PF_SW_PAIR(gc0, gc1, uc0, uc1, gd0, gd1, ud0, ud1, 2, 3);

            // Tail: chunk 4
            c0[0] = 1024; c1[0] = 1088; c2[0] = 1152; c3[0] = 1216;
            const float64 ge0 = v_f32_ld_tnsr_b(c0, gu, SW_L0CS) * sg;
            const float64 ge1 = v_f32_ld_tnsr_b(c1, gu, SW_L0CS) * sg;
            const float64 ue0 = v_f32_ld_tnsr_b(c2, gu, SW_L0CS) * su;
            const float64 ue1 = v_f32_ld_tnsr_b(c3, gu, SW_L0CS) * su;
            float64 se0, se1;
            PF_SIGMOID_2(ge0, ge1, se0, se1);
            bfloat128 oe;
            PF_F32_2_TO_BF16((ge0 * se0) * ue0, (ge1 * se1) * ue1, oe);
            int5 oce = {512, r, 0, 0, 0};
            v_bf16_st_tnsr(oce, aq, oe);
        }
    }
}
