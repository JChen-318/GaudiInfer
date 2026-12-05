// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=8 Chunkwise-8 GDN Prep (LUT-free, 0 vector/scalar races):
// Computes L2-normed K[0..7] and Q[0..7] -> kq_out f32 [128, 16, 48] (for FP32 MME v8_gdn_skq: KQ @ S_0^T),
// plus dec[0..7], beta[0..7], D[0..7], strictly-lower G[t,j] = gamma_{t,j}*(k_j.k_t),
// and lower-triangular A[t,j] = gamma_{t,j}*(k_j.q_t) -> meta f32 [192, 48].
// Tensors (dim 0 fastest):
//   qkv_c   bf16 [10240, 8]
//   ba      bf16 [96, 8]
//   neg_a   f32  [48]
//   dt_bias f32  [48]
//   kq_out  f32  [128, 16, 48]
//   meta    f32  [192, 48]
// Index space: [48] (2 heads/TPC across 24 TPCs). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64_pair_t c8_bf16_to_f32_linear(bfloat128 input) {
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

static inline float64 c8_softplus_v(float64 x) {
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

__local__ float64 c8_qlo[8], c8_qhi[8], c8_klo[8], c8_khi[8];
__local__ float64 c8_dec[8];

void main(tensor qkv_c, tensor ba, tensor neg_a, tensor dt_bias, tensor kq_out, tensor meta)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HK = 16;
    const int HV = get_dim_size(neg_a, 0);
    const int REP = HV / HK;
    const int k_off = HK * 128;  // 2048
    const float q_scale = 0.08838834764831845f;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    for (int vh = start[0]; vh < end[0]; ++vh) {
        const int kh = vh / REP;
        int5 sc = {vh, 0, 0, 0, 0};
        const float na_s = s_f32_ld_g((__global__ float*)gen_addr(sc, neg_a));
        const float db_s = s_f32_ld_g((__global__ float*)gen_addr(sc, dt_bias));

        float64 m0 = 0.0f;
        float64 D_cur = 1.0f;
        for (int t = 0; t < 8; ++t) {
            int5 pc = {kh << 7, t, 0, 0, 0};
            const float64_pair_t qf = c8_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
            pc[0] = k_off + (kh << 7);
            const float64_pair_t kf = c8_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
            const float64 qn = positive_rsqrt(row_sum(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2)) + 1.0e-6f) * q_scale;
            const float64 kn = positive_rsqrt(row_sum(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2)) + 1.0e-6f);
            const float64 ql = qf.v1 * qn, qh = qf.v2 * qn;
            const float64 kl = kf.v1 * kn, khv = kf.v2 * kn;
            c8_qlo[t] = ql; c8_qhi[t] = qh;
            c8_klo[t] = kl; c8_khi[t] = khv;

            int5 kc = {0, t, vh, 0, 0};
            v_f32_st_tnsr(kc, kq_out, kl);  kc[0] = 64; v_f32_st_tnsr(kc, kq_out, khv);
            int5 qc = {0, 8 + t, vh, 0, 0};
            v_f32_st_tnsr(qc, kq_out, ql);  qc[0] = 64; v_f32_st_tnsr(qc, kq_out, qh);

            int5 bc = {vh, t, 0, 0, 0};
            const float b_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
            bc[0] = HV + vh;
            const float a_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
            const float64 beta = ink_sigmoid((float64)b_s);
            const float64 dec  = ink_exp((float64)na_s * c8_softplus_v((float64)(a_s + db_s)));
            c8_dec[t] = dec;
            D_cur = D_cur * dec;

            m0 = v_f32_sel_eq_i32_b(ilanes, t,      dec,   m0);
            m0 = v_f32_sel_eq_i32_b(ilanes, 8 + t,  beta,  m0);
            m0 = v_f32_sel_eq_i32_b(ilanes, 16 + t, D_cur, m0);
        }

        // Build strictly-lower G[t*8+j] = gamma_{t,j} * (k_j.k_t) and lower A[t*8+j] = gamma_{t,j} * (k_j.q_t)
        float64 m1 = 0.0f, m2 = 0.0f;
        for (int t = 0; t < 8; ++t) {
            const float64 qtl = c8_qlo[t], qth = c8_qhi[t];
            const float64 ktl = c8_klo[t], kth = c8_khi[t];
            float64 gam = 1.0f;
            for (int j = t; j >= 0; --j) {
                const float64 kjl = c8_klo[j], kjh = c8_khi[j];
                const float64 aq = row_sum(v_f32_mac_b(kjh, qth, kjl * qtl)) * gam;
                m2 = v_f32_sel_eq_i32_b(ilanes, (t << 3) + j, aq, m2);
                if (j < t) {
                    const float64 gk = row_sum(v_f32_mac_b(kjh, kth, kjl * ktl)) * gam;
                    m1 = v_f32_sel_eq_i32_b(ilanes, (t << 3) + j, gk, m1);
                }
                gam = gam * c8_dec[j];
            }
        }

        int5 mc = {0, vh, 0, 0, 0};
        v_f32_st_tnsr(mc, meta, m0);
        mc[0] = 64;  v_f32_st_tnsr(mc, meta, m1);
        mc[0] = 128; v_f32_st_tnsr(mc, meta, m2);
    }
}
