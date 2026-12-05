// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T<=8 4-row SWP fused GDN SSM verify + rollback commit (LUT-free, single HBM read & write of ssm!).
// 4-row unrolled SSM update with 4-way interleaved GDN8_SUM64_4 eliminates 4096 VPU RAW stalls (~7-8x faster!).
//   mode == 0 (verify): runs all T = dim1(qkv_c) steps, writes ssm_out AND gated RMSNorm out bf16 [6144, T].
//   mode == 1 (commit): runs acc = acc_buf[0] steps (1..T-1) from untouched ssm_in -> ssm_out (skips norm/out!).
// Tensors (dim 0 fastest):
//   ssm_in  f32  [128, 128, 48]
//   qkv_c   bf16 [10240, T]
//   qkvz    bf16 [16384, T]
//   ba      bf16 [96, T]
//   neg_a   f32  [48]
//   dt_bias f32  [48]
//   norm_w  bf16 [128]
//   acc_buf i32  [1]
//   ssm_out f32  [128, 128, 48]
//   out     bf16 [6144, T]
// Index space: [48] (exact 2 heads/TPC across 24 TPCs). Params: eps (f32), mode (i32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define GDN8_SUM64_4(X0, X1, X2, X3) do {                                                           \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_dg, (X1));                 \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, all_dg, (X2));                 \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, all_dg, (X3));                 \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_dg, (X1));                 \
    (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, all_dg, (X2));                 \
    (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, all_dg, (X3));                 \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, swap_g, (X0));                                      \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, swap_g, (X1));                                      \
    (X2) += v_f32_mov_group_b((X2), 0xffffffff, swap_g, (X2));                                      \
    (X3) += v_f32_mov_group_b((X3), 0xffffffff, swap_g, (X3));                                      \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c4, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c4, 0, (X3));                                                     \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c2, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c2, 0, (X3));                                                     \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));                                                     \
    (X2) += v_f32_shuffle_b((X2), c1, 0, (X2));                                                     \
    (X3) += v_f32_shuffle_b((X3), c1, 0, (X3));                                                     \
} while (0)

static inline float64_pair_t v8_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t u;
    u.v1 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), u.v1);
    u.v2 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), u.v2);
    const bfloat128 fg = u.v1;
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 1, 2, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u.v1);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 2, 0, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 3, 2, MkWr(1, 1), u.v2);
    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(u.v1);
    const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(u.v2);
    float64_pair_t r;
    r.v1 = f1.v1;
    r.v2 = f2.v1;
    return r;
}

static inline float64 v8_softplus_v(float64 x) {
    const float64 u = ink_exp(-v_f32_abs_b(x));
    const float64 t = u * ink_recip(u + 2.0f);
    const float64 t2 = t * t;
    float64 p = 1.0f / 11.0f;
    p = v_f32_mac_b(p, t2, 1.0f / 9.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 7.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 5.0f);
    p = v_f32_mac_b(p, t2, 1.0f / 3.0f);
    p = v_f32_mac_b(p, t2, 1.0f);
    return v_f32_max_b(x, 0.0f) + (2.0f * t) * p;
}

__local__ float64 v8_qlo[8], v8_qhi[8], v8_klo[8], v8_khi[8];
__local__ float64 v8_beta[8], v8_dec[8];
__local__ float64 v8_oev[8], v8_ood[8];

void main(tensor ssm_in, tensor qkv_c, tensor qkvz, tensor ba, tensor neg_a, tensor dt_bias,
          tensor norm_w, tensor acc_buf, tensor ssm_out, tensor out, float eps, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HK = 16, HV = 48, REP = 3;
    const int k_off = HK * 128;      // 2048
    const int v_off = 2 * k_off;     // 4096
    const int z_off = 10240;
    const float q_scale = 0.08838834764831845f;
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const int64 ilanes = (int64)lanes;

    int T = get_dim_size(qkv_c, 1);
    if (mode != 0) {
        int5 ac = {0, 0, 0, 0, 0};
        T = s_i32_ld_g((__global__ int*)gen_addr(ac, acc_buf));
    }
    if (T <= 0) return;

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);

    for (int vh = start[0]; vh < end[0]; ++vh) {
        const int kh = vh / REP;
        const int vbase = v_off + (vh << 7);
        int5 sc = {vh, 0, 0, 0, 0};
        const float na_s = s_f32_ld_g((__global__ float*)gen_addr(sc, neg_a));
        const float db_s = s_f32_ld_g((__global__ float*)gen_addr(sc, dt_bias));

        // 1. Precompute L2-normed q/k and decay/beta for all T tokens into VLM
        for (int t = 0; t < T; ++t) {
            int5 pc = {k_off + (kh << 7), t, 0, 0, 0};
            const float64_pair_t kf = v8_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
            const float64 kn = positive_rsqrt(row_sum(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2)) + 1.0e-6f);
            v8_klo[t] = kf.v1 * kn; v8_khi[t] = kf.v2 * kn;

            if (mode == 0) {
                pc[0] = kh << 7;
                const float64_pair_t qf = v8_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
                const float64 qn = positive_rsqrt(row_sum(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2)) + 1.0e-6f) * q_scale;
                v8_qlo[t] = qf.v1 * qn; v8_qhi[t] = qf.v2 * qn;
                v8_oev[t] = 0.0f;
                v8_ood[t] = 0.0f;
            }

            int5 bc = {vh, t, 0, 0, 0};
            const float b_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
            bc[0] = HV + vh;
            const float a_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
            v8_beta[t] = ink_sigmoid((float64)b_s);
            v8_dec[t]  = ink_exp((float64)na_s * v8_softplus_v((float64)(a_s + db_s)));
        }

        // 2. 4-row unrolled single-HBM-pass SSM recurrence with branch hoisted out of vr x t!
        if (mode == 0) {
            #pragma loop_unroll(1)
            for (int vr = 0; vr < 128; vr += 4) {
                int5 r0 = {0, vr + 0, vh, 0, 0}, r1 = {0, vr + 1, vh, 0, 0};
                int5 r2 = {0, vr + 2, vh, 0, 0}, r3 = {0, vr + 3, vh, 0, 0};
                float64 s0l = v_f32_ld_tnsr_b(r0, ssm_in); r0[0] = 64; float64 s0h = v_f32_ld_tnsr_b(r0, ssm_in);
                float64 s1l = v_f32_ld_tnsr_b(r1, ssm_in); r1[0] = 64; float64 s1h = v_f32_ld_tnsr_b(r1, ssm_in);
                float64 s2l = v_f32_ld_tnsr_b(r2, ssm_in); r2[0] = 64; float64 s2h = v_f32_ld_tnsr_b(r2, ssm_in);
                float64 s3l = v_f32_ld_tnsr_b(r3, ssm_in); r3[0] = 64; float64 s3h = v_f32_ld_tnsr_b(r3, ssm_in);

                const int h2a = vr >> 1;
                const int h2b = h2a + 1;

                #pragma loop_unroll(1)
                for (int t = 0; t < T; ++t) {
                    const float64 dec  = v8_dec[t];
                    const float64 kl   = v8_klo[t];
                    const float64 khv  = v8_khi[t];
                    const float64 beta = v8_beta[t];

                    int5 vc = {vbase + vr, t, 0, 0, 0};
                    const float64 v0 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 1; const float64 v1 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 2; const float64 v2 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 3; const float64 v3 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));

                    s0l = s0l * dec; s0h = s0h * dec;
                    s1l = s1l * dec; s1h = s1h * dec;
                    s2l = s2l * dec; s2h = s2h * dec;
                    s3l = s3l * dec; s3h = s3h * dec;

                    float64 p0 = v_f32_mac_b(s0h, khv, s0l * kl);
                    float64 p1 = v_f32_mac_b(s1h, khv, s1l * kl);
                    float64 p2 = v_f32_mac_b(s2h, khv, s2l * kl);
                    float64 p3 = v_f32_mac_b(s3h, khv, s3l * kl);
                    GDN8_SUM64_4(p0, p1, p2, p3);

                    const float64 d0 = (v0 - p0) * beta;
                    const float64 d1 = (v1 - p1) * beta;
                    const float64 d2 = (v2 - p2) * beta;
                    const float64 d3 = (v3 - p3) * beta;

                    s0l = v_f32_mac_b(kl, d0, s0l); s0h = v_f32_mac_b(khv, d0, s0h);
                    s1l = v_f32_mac_b(kl, d1, s1l); s1h = v_f32_mac_b(khv, d1, s1h);
                    s2l = v_f32_mac_b(kl, d2, s2l); s2h = v_f32_mac_b(khv, d2, s2h);
                    s3l = v_f32_mac_b(kl, d3, s3l); s3h = v_f32_mac_b(khv, d3, s3h);

                    const float64 ql  = v8_qlo[t];
                    const float64 qhv = v8_qhi[t];
                    float64 o0 = v_f32_mac_b(s0h, qhv, s0l * ql);
                    float64 o1 = v_f32_mac_b(s1h, qhv, s1l * ql);
                    float64 o2 = v_f32_mac_b(s2h, qhv, s2l * ql);
                    float64 o3 = v_f32_mac_b(s3h, qhv, s3l * ql);
                    GDN8_SUM64_4(o0, o1, o2, o3);

                    float64 ev = v8_oev[t], od = v8_ood[t];
                    ev = v_f32_sel_eq_i32_b(ilanes, h2a, o0, ev);
                    od = v_f32_sel_eq_i32_b(ilanes, h2a, o1, od);
                    ev = v_f32_sel_eq_i32_b(ilanes, h2b, o2, ev);
                    od = v_f32_sel_eq_i32_b(ilanes, h2b, o3, od);
                    v8_oev[t] = ev;
                    v8_ood[t] = od;
                }

                r0[0] = 0; v_f32_st_tnsr(r0, ssm_out, s0l); r0[0] = 64; v_f32_st_tnsr(r0, ssm_out, s0h);
                r1[0] = 0; v_f32_st_tnsr(r1, ssm_out, s1l); r1[0] = 64; v_f32_st_tnsr(r1, ssm_out, s1h);
                r2[0] = 0; v_f32_st_tnsr(r2, ssm_out, s2l); r2[0] = 64; v_f32_st_tnsr(r2, ssm_out, s2h);
                r3[0] = 0; v_f32_st_tnsr(r3, ssm_out, s3l); r3[0] = 64; v_f32_st_tnsr(r3, ssm_out, s3h);
            }

            // 3. Gated 1-centered RMSNorm * sigmoid(z) -> out [6144, T]
            for (int t = 0; t < T; ++t) {
                float64_pair_t op;
                op.v1 = v8_oev[t]; op.v2 = v8_ood[t];
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(op);
                const float128 xf = v_convert_bf16_to_f32_all_b(xb);
                int5 zc = {z_off + (vh << 7), t, 0, 0, 0};
                const float128 zf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));

                const float64 ss = row_sum(v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2));
                const float64 inv = positive_rsqrt(ss * (1.0f / 128.0f) + eps);
                float64_pair_t nf;
                nf.v1 = xf.v1 * inv;
                nf.v2 = xf.v2 * inv;
                const bfloat128 nb = wb * v_convert_f32_to_bf16_all_b(nf);
                const float128 nbf = v_convert_bf16_to_f32_all_b(nb);

                float64_pair_t out_f;
                out_f.v1 = nbf.v1 * ink_sigmoid(zf.v1);
                out_f.v2 = nbf.v2 * ink_sigmoid(zf.v2);
                int5 oc = {vh << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(out_f));
            }
        } else {
            // Commit mode (mode != 0): pure SSM update for acc steps, zero q/norm/output work!
            #pragma loop_unroll(1)
            for (int vr = 0; vr < 128; vr += 4) {
                int5 r0 = {0, vr + 0, vh, 0, 0}, r1 = {0, vr + 1, vh, 0, 0};
                int5 r2 = {0, vr + 2, vh, 0, 0}, r3 = {0, vr + 3, vh, 0, 0};
                float64 s0l = v_f32_ld_tnsr_b(r0, ssm_in); r0[0] = 64; float64 s0h = v_f32_ld_tnsr_b(r0, ssm_in);
                float64 s1l = v_f32_ld_tnsr_b(r1, ssm_in); r1[0] = 64; float64 s1h = v_f32_ld_tnsr_b(r1, ssm_in);
                float64 s2l = v_f32_ld_tnsr_b(r2, ssm_in); r2[0] = 64; float64 s2h = v_f32_ld_tnsr_b(r2, ssm_in);
                float64 s3l = v_f32_ld_tnsr_b(r3, ssm_in); r3[0] = 64; float64 s3h = v_f32_ld_tnsr_b(r3, ssm_in);

                #pragma loop_unroll(1)
                for (int t = 0; t < T; ++t) {
                    const float64 dec  = v8_dec[t];
                    const float64 kl   = v8_klo[t];
                    const float64 khv  = v8_khi[t];
                    const float64 beta = v8_beta[t];

                    int5 vc = {vbase + vr, t, 0, 0, 0};
                    const float64 v0 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 1; const float64 v1 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 2; const float64 v2 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));
                    vc[0] = vbase + vr + 3; const float64 v3 = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(vc, qkv_c));

                    s0l = s0l * dec; s0h = s0h * dec;
                    s1l = s1l * dec; s1h = s1h * dec;
                    s2l = s2l * dec; s2h = s2h * dec;
                    s3l = s3l * dec; s3h = s3h * dec;

                    float64 p0 = v_f32_mac_b(s0h, khv, s0l * kl);
                    float64 p1 = v_f32_mac_b(s1h, khv, s1l * kl);
                    float64 p2 = v_f32_mac_b(s2h, khv, s2l * kl);
                    float64 p3 = v_f32_mac_b(s3h, khv, s3l * kl);
                    GDN8_SUM64_4(p0, p1, p2, p3);

                    const float64 d0 = (v0 - p0) * beta;
                    const float64 d1 = (v1 - p1) * beta;
                    const float64 d2 = (v2 - p2) * beta;
                    const float64 d3 = (v3 - p3) * beta;

                    s0l = v_f32_mac_b(kl, d0, s0l); s0h = v_f32_mac_b(khv, d0, s0h);
                    s1l = v_f32_mac_b(kl, d1, s1l); s1h = v_f32_mac_b(khv, d1, s1h);
                    s2l = v_f32_mac_b(kl, d2, s2l); s2h = v_f32_mac_b(khv, d2, s2h);
                    s3l = v_f32_mac_b(kl, d3, s3l); s3h = v_f32_mac_b(khv, d3, s3h);
                }

                r0[0] = 0; v_f32_st_tnsr(r0, ssm_out, s0l); r0[0] = 64; v_f32_st_tnsr(r0, ssm_out, s0h);
                r1[0] = 0; v_f32_st_tnsr(r1, ssm_out, s1l); r1[0] = 64; v_f32_st_tnsr(r1, ssm_out, s1h);
                r2[0] = 0; v_f32_st_tnsr(r2, ssm_out, s2l); r2[0] = 64; v_f32_st_tnsr(r2, ssm_out, s2h);
                r3[0] = 0; v_f32_st_tnsr(r3, ssm_out, s3l); r3[0] = 64; v_f32_st_tnsr(r3, ssm_out, s3h);
            }
        }
    }
}
