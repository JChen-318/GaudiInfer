// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Hyper-Connection residual injection (LUT-free, Direct & Synapse safe, 128-lane BF16 2-deep SWP!):
//   inj[s, t] = bf16(2.0f * sigmoid(inj_raw[s, t] * 0.25f))
//   h_out[s*H + c, t] = bf16(h[s*H + c, t] + bf16(y[c, t] * inj[s, t]))
// Exact native BF16 mul + add (bit-exact to F32 round-to-BF16 mul + add!) with 4-way sigmoid + 2-deep column SWP.
// Tensors (dim 0 fastest): h bf16 [10240, T], y bf16 [2560, T], inj_raw bf16 [4, T], h_out bf16 [10240, T].
// Index space: [20, T] (20 x 128 = 2560). Params: none.

#define HCI_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f);                               \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f);                               \
        const float64 xc2_ = v_f32_max_b(-v_f32_abs_b(X2), -87.0f);                               \
        const float64 xc3_ = v_f32_max_b(-v_f32_abs_b(X3), -87.0f);                               \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f;         \
        const float64 t2_ = xc2_ * 1.4426950408889634f, t3_ = xc3_ * 1.4426950408889634f;         \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);   \
        p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);   \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);   \
        p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);   \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);            \
        p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);            \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23), e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_, d2_ = 1.0f + e2_, d3_ = 1.0f + e3_;     \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                              \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                              \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                              \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                              \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                           \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                           \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                           \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                           \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_);                                  \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_);                                  \
        (O2) = v_f32_sel_less_f32_b((X2), 0.0f, e2_ * r2_, r2_);                                  \
        (O3) = v_f32_sel_less_f32_b((X3), 0.0f, e3_ * r3_, r3_);                                  \
    } while (0)

#define HCI_EMIT(YB, VH0, VH1, VH2, VH3, COL, T_IDX) do { \
        const bfloat128 p0_ = v_bf16_mul_b((YB), wb0); \
        const bfloat128 p1_ = v_bf16_mul_b((YB), wb1); \
        const bfloat128 p2_ = v_bf16_mul_b((YB), wb2); \
        const bfloat128 p3_ = v_bf16_mul_b((YB), wb3); \
        const bfloat128 o0_ = v_bf16_add_b((VH0), p0_); \
        const bfloat128 o1_ = v_bf16_add_b((VH1), p1_); \
        const bfloat128 o2_ = v_bf16_add_b((VH2), p2_); \
        const bfloat128 o3_ = v_bf16_add_b((VH3), p3_); \
        int5 oc0_ = {(COL),      (T_IDX), 0, 0, 0}, oc1_ = {H + (COL),  (T_IDX), 0, 0, 0}; \
        int5 oc2_ = {H2 + (COL), (T_IDX), 0, 0, 0}, oc3_ = {H3 + (COL), (T_IDX), 0, 0, 0}; \
        v_bf16_st_tnsr(oc0_, h_out, o0_); \
        v_bf16_st_tnsr(oc1_, h_out, o1_); \
        v_bf16_st_tnsr(oc2_, h_out, o2_); \
        v_bf16_st_tnsr(oc3_, h_out, o3_); \
    } while (0)

void main(tensor h, tensor y, tensor inj_raw, tensor h_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(y, 0);
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int cs0 = start[0], cs1 = end[0];
    if (cs0 >= cs1) return;

    for (int t = start[1]; t < end[1]; ++t) {
        int5 ic = {0, t, 0, 0, 0};
        const float64 r0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 1;
        const float64 r1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 2;
        const float64 r2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 3;
        const float64 r3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        float64 s0, s1, s2, s3;
        HCI_SIG4_F32(r0, r1, r2, r3, s0, s1, s2, s3);
        float64_pair_t p;
        p.v1 = 2.0f * s0; p.v2 = p.v1; const bfloat128 wb0 = v_convert_f32_to_bf16_all_b(p);
        p.v1 = 2.0f * s1; p.v2 = p.v1; const bfloat128 wb1 = v_convert_f32_to_bf16_all_b(p);
        p.v1 = 2.0f * s2; p.v2 = p.v1; const bfloat128 wb2 = v_convert_f32_to_bf16_all_b(p);
        p.v1 = 2.0f * s3; p.v2 = p.v1; const bfloat128 wb3 = v_convert_f32_to_bf16_all_b(p);

        int col = cs0 << 7;
        int5 yc = {col, t, 0, 0, 0};
        int5 c0 = {col, t, 0, 0, 0}, c1 = {H + col, t, 0, 0, 0};
        int5 c2 = {H2 + col, t, 0, 0, 0}, c3 = {H3 + col, t, 0, 0, 0};
        bfloat128 yb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
        bfloat128 h0 = v_bf16_ld_tnsr_b(c0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(c1, h, SW_L0CS);
        bfloat128 h2 = v_bf16_ld_tnsr_b(c2, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(c3, h, SW_L0CS);

        #pragma loop_unroll(1)
        for (int c = cs0; c < cs1 - 1; ++c) {
            const int ncol = (c + 1) << 7;
            yc[0] = ncol; c0[0] = ncol; c1[0] = H + ncol; c2[0] = H2 + ncol; c3[0] = H3 + ncol;
            const bfloat128 nyb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
            const bfloat128 nh0 = v_bf16_ld_tnsr_b(c0, h, SW_L0CS), nh1 = v_bf16_ld_tnsr_b(c1, h, SW_L0CS);
            const bfloat128 nh2 = v_bf16_ld_tnsr_b(c2, h, SW_L0CS), nh3 = v_bf16_ld_tnsr_b(c3, h, SW_L0CS);
            HCI_EMIT(yb, h0, h1, h2, h3, col, t);
            yb = nyb; h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            col = ncol;
        }
        HCI_EMIT(yb, h0, h1, h2, h3, col, t);
    }
}
