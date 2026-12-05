// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Hyper-Connection input mix (LUT-free, 128-wide native BF16 4-way sigmoid + F32 accumulate + 2-deep SWP!).
//   mixed[c, t] = bf16(0.25f * sum_{s=0..3} sigmoid(u_raw[s*2560+c, t]) * hn[s*2560+c, t])
// 4-way interleaving fully hides Gaudi2's 4-cycle VPU latency!
// Tensors (dim 0 fastest): hn bf16 [10240, T], u_raw bf16 [10240, T], mixed bf16 [2560, T].
// Index space: [20, T] or flat [20*T, 1]. Params: none.

#define HCM_SIG4_BF16(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const bfloat128 xc0_ = v_bf16_max_b(c_z - v_bf16_abs_b((X0)), c_mn);                       \
        const bfloat128 xc1_ = v_bf16_max_b(c_z - v_bf16_abs_b((X1)), c_mn);                       \
        const bfloat128 xc2_ = v_bf16_max_b(c_z - v_bf16_abs_b((X2)), c_mn);                       \
        const bfloat128 xc3_ = v_bf16_max_b(c_z - v_bf16_abs_b((X3)), c_mn);                       \
        const bfloat128 t0_ = xc0_ * c_l2e, t1_ = xc1_ * c_l2e;                                    \
        const bfloat128 t2_ = xc2_ * c_l2e, t3_ = xc3_ * c_l2e;                                    \
        const short128 n0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                                \
        const short128 n1_ = v_convert_bf16_to_i16_b(t1_, SW_RHNE);                                \
        const short128 n2_ = v_convert_bf16_to_i16_b(t2_, SW_RHNE);                                \
        const short128 n3_ = v_convert_bf16_to_i16_b(t3_, SW_RHNE);                                \
        const bfloat128 f0_ = t0_ - v_convert_i16_to_bf16_b(n0_, 0);                               \
        const bfloat128 f1_ = t1_ - v_convert_i16_to_bf16_b(n1_, 0);                               \
        const bfloat128 f2_ = t2_ - v_convert_i16_to_bf16_b(n2_, 0);                               \
        const bfloat128 f3_ = t3_ - v_convert_i16_to_bf16_b(n3_, 0);                               \
        bfloat128 p0_ = v_bf16_mac_b(c_c2, f0_, c_c1), p1_ = v_bf16_mac_b(c_c2, f1_, c_c1);        \
        bfloat128 p2_ = v_bf16_mac_b(c_c2, f2_, c_c1), p3_ = v_bf16_mac_b(c_c2, f3_, c_c1);        \
        p0_ = v_bf16_mac_b(p0_, f0_, c_one); p1_ = v_bf16_mac_b(p1_, f1_, c_one);                  \
        p2_ = v_bf16_mac_b(p2_, f2_, c_one); p3_ = v_bf16_mac_b(p3_, f3_, c_one);                  \
        const short128 eb0_ = (n0_ + (short128)127) << 7, eb1_ = (n1_ + (short128)127) << 7;       \
        const short128 eb2_ = (n2_ + (short128)127) << 7, eb3_ = (n3_ + (short128)127) << 7;       \
        const bfloat128 e0_ = p0_ * (*((bfloat128*)&eb0_)), e1_ = p1_ * (*((bfloat128*)&eb1_));    \
        const bfloat128 e2_ = p2_ * (*((bfloat128*)&eb2_)), e3_ = p3_ * (*((bfloat128*)&eb3_));    \
        bfloat128 r0_ = v_bf16_mac_b(c_rc3, e0_, c_rc2), r1_ = v_bf16_mac_b(c_rc3, e1_, c_rc2);    \
        bfloat128 r2_ = v_bf16_mac_b(c_rc3, e2_, c_rc2), r3_ = v_bf16_mac_b(c_rc3, e3_, c_rc2);    \
        r0_ = v_bf16_mac_b(r0_, e0_, c_rc1); r1_ = v_bf16_mac_b(r1_, e1_, c_rc1);                  \
        r2_ = v_bf16_mac_b(r2_, e2_, c_rc1); r3_ = v_bf16_mac_b(r3_, e3_, c_rc1);                  \
        r0_ = v_bf16_mac_b(r0_, e0_, c_one); r1_ = v_bf16_mac_b(r1_, e1_, c_one);                  \
        r2_ = v_bf16_mac_b(r2_, e2_, c_one); r3_ = v_bf16_mac_b(r3_, e3_, c_one);                  \
        (O0) = v_bf16_sel_less_bf16_b((X0), c_z, e0_ * r0_, r0_);                                  \
        (O1) = v_bf16_sel_less_bf16_b((X1), c_z, e1_ * r1_, r1_);                                  \
        (O2) = v_bf16_sel_less_bf16_b((X2), c_z, e2_ * r2_, r2_);                                  \
        (O3) = v_bf16_sel_less_bf16_b((X3), c_z, e3_ * r3_, r3_);                                  \
    } while (0)

#define HCM_EMIT(U0, U1, U2, U3, VH0, VH1, VH2, VH3, COL, T_IDX) do {                              \
        bfloat128 s0_, s1_, s2_, s3_;                                                              \
        HCM_SIG4_BF16((U0), (U1), (U2), (U3), s0_, s1_, s2_, s3_);                                 \
        float128 acc_ = {0};                                                                       \
        acc_ = v_bf16_mac_acc32_b(s0_, (VH0), acc_, 0);                                            \
        acc_ = v_bf16_mac_acc32_b(s1_, (VH1), acc_, 0);                                            \
        acc_ = v_bf16_mac_acc32_b(s2_, (VH2), acc_, 0);                                            \
        acc_ = v_bf16_mac_acc32_b(s3_, (VH3), acc_, 0);                                            \
        float64_pair_t out_;                                                                       \
        out_.v1 = acc_.v1 * 0.25f;                                                                 \
        out_.v2 = acc_.v2 * 0.25f;                                                                 \
        int5 oc_ = {(COL), (T_IDX), 0, 0, 0};                                                      \
        v_bf16_st_tnsr(oc_, mixed, v_convert_f32_to_bf16_all_b(out_));                             \
    } while (0)

void main(tensor hn, tensor u_raw, tensor mixed)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(mixed, 0);
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int NC = H >> 7;
    const int T  = get_dim_size(mixed, 1);

    const bfloat128 c_z   = (bfloat128)(bf16)0.0f;
    const bfloat128 c_mn  = (bfloat128)(bf16)(-86.0f);
    const bfloat128 c_l2e = (bfloat128)(bf16)1.44269504f;
    const bfloat128 c_c2  = (bfloat128)(bf16)0.24022651f;
    const bfloat128 c_c1  = (bfloat128)(bf16)0.69314718f;
    const bfloat128 c_one = (bfloat128)(bf16)1.0f;
    const bfloat128 c_rc3 = (bfloat128)(bf16)(-0.2250f);
    const bfloat128 c_rc2 = (bfloat128)(bf16)0.6750f;
    const bfloat128 c_rc1 = (bfloat128)(bf16)(-0.9500f);

    if (T > 1 && start[1] == 0 && end[1] == 1 && (end[0] > NC || start[0] > 0)) {
        const int i0 = start[0], i1 = end[0];
        if (i0 >= i1) return;
        int t_cur = i0 / NC;
        int col_cur = (i0 - t_cur * NC) << 7;
        int5 c0 = {col_cur, t_cur, 0, 0, 0}, c1 = {H + col_cur, t_cur, 0, 0, 0};
        int5 c2 = {H2 + col_cur, t_cur, 0, 0, 0}, c3 = {H3 + col_cur, t_cur, 0, 0, 0};
        bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u_raw), u1 = v_bf16_ld_tnsr_b(c1, u_raw);
        bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u_raw), u3 = v_bf16_ld_tnsr_b(c3, u_raw);
        bfloat128 h0 = v_bf16_ld_tnsr_b(c0, hn),    h1 = v_bf16_ld_tnsr_b(c1, hn);
        bfloat128 h2 = v_bf16_ld_tnsr_b(c2, hn),    h3 = v_bf16_ld_tnsr_b(c3, hn);
        #pragma loop_unroll(1)
        for (int idx = i0; idx < i1 - 1; ++idx) {
            const int nt = (idx + 1) / NC;
            const int ncol = ((idx + 1) - nt * NC) << 7;
            c0[0] = ncol;      c0[1] = nt; c1[0] = H + ncol;  c1[1] = nt;
            c2[0] = H2 + ncol; c2[1] = nt; c3[0] = H3 + ncol; c3[1] = nt;
            const bfloat128 nu0 = v_bf16_ld_tnsr_b(c0, u_raw), nu1 = v_bf16_ld_tnsr_b(c1, u_raw);
            const bfloat128 nu2 = v_bf16_ld_tnsr_b(c2, u_raw), nu3 = v_bf16_ld_tnsr_b(c3, u_raw);
            const bfloat128 nh0 = v_bf16_ld_tnsr_b(c0, hn),    nh1 = v_bf16_ld_tnsr_b(c1, hn);
            const bfloat128 nh2 = v_bf16_ld_tnsr_b(c2, hn),    nh3 = v_bf16_ld_tnsr_b(c3, hn);
            HCM_EMIT(u0, u1, u2, u3, h0, h1, h2, h3, col_cur, t_cur);
            u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            t_cur = nt; col_cur = ncol;
        }
        HCM_EMIT(u0, u1, u2, u3, h0, h1, h2, h3, col_cur, t_cur);
        return;
    }

    const int cs0 = start[0], cs1 = end[0];
    if (cs0 >= cs1) return;
    for (int t = start[1]; t < end[1]; ++t) {
        int col = cs0 << 7;
        int5 c0 = {col, t, 0, 0, 0}, c1 = {H + col, t, 0, 0, 0};
        int5 c2 = {H2 + col, t, 0, 0, 0}, c3 = {H3 + col, t, 0, 0, 0};
        bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS), u1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
        bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS), u3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
        bfloat128 h0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS),    h1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
        bfloat128 h2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS),    h3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
        #pragma loop_unroll(1)
        for (int c = cs0; c < cs1 - 1; ++c) {
            const int ncol = (c + 1) << 7;
            c0[0] = ncol; c1[0] = H + ncol; c2[0] = H2 + ncol; c3[0] = H3 + ncol;
            const bfloat128 nu0 = v_bf16_ld_tnsr_b(c0, u_raw, SW_L0CS), nu1 = v_bf16_ld_tnsr_b(c1, u_raw, SW_L0CS);
            const bfloat128 nu2 = v_bf16_ld_tnsr_b(c2, u_raw, SW_L0CS), nu3 = v_bf16_ld_tnsr_b(c3, u_raw, SW_L0CS);
            const bfloat128 nh0 = v_bf16_ld_tnsr_b(c0, hn, SW_L0CS),    nh1 = v_bf16_ld_tnsr_b(c1, hn, SW_L0CS);
            const bfloat128 nh2 = v_bf16_ld_tnsr_b(c2, hn, SW_L0CS),    nh3 = v_bf16_ld_tnsr_b(c3, hn, SW_L0CS);
            HCM_EMIT(u0, u1, u2, u3, h0, h1, h2, h3, col, t);
            u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            col = ncol;
        }
        HCM_EMIT(u0, u1, u2, u3, h0, h1, h2, h3, col, t);
    }
}
