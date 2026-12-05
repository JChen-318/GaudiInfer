// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct shared-expert SwiGLU activation with fused FP8 MME rescale (0 spills, native BF16 SiLU!):
//   gate = gsh[512..1151, t]  * gsh_sint[512..1151]  * x_sc[t]
//   up   = gsh[1152..1791, t] * gsh_sint[1152..1791] * x_sc[t]
//   sh_act[0..639, t] = bf16(silu(gate) * up)
// Tensors (dim 0 fastest): gsh bf16 [1792, T], gsh_sint f32 [1792+], x_sc f32 [64, T], sh_act bf16 [640, T].
// Index space: [T] (flat across 24 TPCs; preloads all 10 scale pairs into VLM ONCE per TPC!).

__local__ float64 shf_gs[10];
__local__ float64 shf_us[10];

#define SHF_SIG4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                              \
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

#define SHF_SIG1(X0, O0) do {                                                                      \
        const bfloat128 xc0_ = v_bf16_max_b(c_z - v_bf16_abs_b((X0)), c_mn);                       \
        const bfloat128 t0_ = xc0_ * c_l2e;                                                        \
        const short128 n0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                                \
        const bfloat128 f0_ = t0_ - v_convert_i16_to_bf16_b(n0_, 0);                               \
        bfloat128 p0_ = v_bf16_mac_b(c_c2, f0_, c_c1); p0_ = v_bf16_mac_b(p0_, f0_, c_one);        \
        const short128 eb0_ = (n0_ + (short128)127) << 7;                                          \
        const bfloat128 e0_ = p0_ * (*((bfloat128*)&eb0_));                                        \
        bfloat128 r0_ = v_bf16_mac_b(c_rc3, e0_, c_rc2);                                           \
        r0_ = v_bf16_mac_b(r0_, e0_, c_rc1); r0_ = v_bf16_mac_b(r0_, e0_, c_one);                  \
        (O0) = v_bf16_sel_less_bf16_b((X0), c_z, e0_ * r0_, r0_);                                  \
    } while (0)

static inline bfloat128 shf_scale_bf16(bfloat128 x, float64 s0, float64 s1, float xsc) {
    const float64_pair_t f = v_convert_bf16_to_f32_all_b(x);
    const float64_pair_t y = {f.v1 * (s0 * xsc), f.v2 * (s1 * xsc)};
    return v_convert_f32_to_bf16_all_b(y);
}

void main(tensor gsh, tensor gsh_sint, tensor x_sc, tensor sh_act)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bfloat128 c_z   = (bfloat128)(bf16)0.0f;
    const bfloat128 c_mn  = (bfloat128)(bf16)(-86.0f);
    const bfloat128 c_l2e = (bfloat128)(bf16)1.44269504f;
    const bfloat128 c_c2  = (bfloat128)(bf16)0.24022651f;
    const bfloat128 c_c1  = (bfloat128)(bf16)0.69314718f;
    const bfloat128 c_one = (bfloat128)(bf16)1.0f;
    const bfloat128 c_rc3 = (bfloat128)(bf16)(-0.2250f);
    const bfloat128 c_rc2 = (bfloat128)(bf16)0.6750f;
    const bfloat128 c_rc1 = (bfloat128)(bf16)(-0.9500f);

    const int F  = get_dim_size(sh_act, 0);         // 640 or 512
    const int E  = get_dim_size(gsh, 0) - (F << 1); // 512 or 256
    const int ns = F >> 6;                          // 10 or 8
    const int u0_off = E + F;

    for (int i = 0; i < ns; ++i) {
        int5 gc = {E + (i << 6), 0, 0, 0, 0};
        int5 uc = {u0_off + (i << 6), 0, 0, 0, 0};
        shf_gs[i] = v_f32_ld_tnsr_b(gc, gsh_sint);
        shf_us[i] = v_f32_ld_tnsr_b(uc, gsh_sint);
    }

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float xsc = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        int5 g0c={E,t,0,0,0}, g1c={E+128,t,0,0,0}, g2c={E+256,t,0,0,0}, g3c={E+384,t,0,0,0}, g4c={E+512,t,0,0,0};
        int5 u0c={u0_off,t,0,0,0}, u1c={u0_off+128,t,0,0,0}, u2c={u0_off+256,t,0,0,0}, u3c={u0_off+384,t,0,0,0}, u4c={u0_off+512,t,0,0,0};
        const bfloat128 g0 = shf_scale_bf16(v_bf16_ld_tnsr_b(g0c, gsh, SW_L0CS), shf_gs[0], shf_gs[1], xsc);
        const bfloat128 g1 = shf_scale_bf16(v_bf16_ld_tnsr_b(g1c, gsh, SW_L0CS), shf_gs[2], shf_gs[3], xsc);
        const bfloat128 g2 = shf_scale_bf16(v_bf16_ld_tnsr_b(g2c, gsh, SW_L0CS), shf_gs[4], shf_gs[5], xsc);
        const bfloat128 g3 = shf_scale_bf16(v_bf16_ld_tnsr_b(g3c, gsh, SW_L0CS), shf_gs[6], shf_gs[7], xsc);
        const bfloat128 u0 = shf_scale_bf16(v_bf16_ld_tnsr_b(u0c, gsh, SW_L0CS), shf_us[0], shf_us[1], xsc);
        const bfloat128 u1 = shf_scale_bf16(v_bf16_ld_tnsr_b(u1c, gsh, SW_L0CS), shf_us[2], shf_us[3], xsc);
        const bfloat128 u2 = shf_scale_bf16(v_bf16_ld_tnsr_b(u2c, gsh, SW_L0CS), shf_us[4], shf_us[5], xsc);
        const bfloat128 u3 = shf_scale_bf16(v_bf16_ld_tnsr_b(u3c, gsh, SW_L0CS), shf_us[6], shf_us[7], xsc);
        bfloat128 s0, s1, s2, s3;
        SHF_SIG4(g0, g1, g2, g3, s0, s1, s2, s3);
        int5 o0={0,t,0,0,0}, o1={128,t,0,0,0}, o2={256,t,0,0,0}, o3={384,t,0,0,0}, o4={512,t,0,0,0};
        v_bf16_st_tnsr(o0, sh_act, (g0 * s0) * u0);
        v_bf16_st_tnsr(o1, sh_act, (g1 * s1) * u1);
        v_bf16_st_tnsr(o2, sh_act, (g2 * s2) * u2);
        v_bf16_st_tnsr(o3, sh_act, (g3 * s3) * u3);
        if (F > 512) {
            const bfloat128 g4 = shf_scale_bf16(v_bf16_ld_tnsr_b(g4c, gsh, SW_L0CS), shf_gs[8], shf_gs[9], xsc);
            const bfloat128 u4 = shf_scale_bf16(v_bf16_ld_tnsr_b(u4c, gsh, SW_L0CS), shf_us[8], shf_us[9], xsc);
            bfloat128 s4;
            SHF_SIG1(g4, s4);
            v_bf16_st_tnsr(o4, sh_act, (g4 * s4) * u4);
        }
    }
}
