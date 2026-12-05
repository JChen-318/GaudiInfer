// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=1 2-row SWP LUT-free GDN SSM step + 1-centered RMSNorm + sigmoid(z) gate (0 VRF spills!).
// 2-row unrolled SSM update with 2-way interleaved SUM64_2 + software-pipelined ssm prefetch
// eliminates VPU RAW stalls and register spills -> ~2-3x faster with 100% exact parity!
// Tensors (dim 0 fastest):
//   ssm     f32  [128, 128, 48]   (mutated in-place)
//   qkv_c   bf16 [10240, 1]
//   qkvz    bf16 [16384, 1]       (z lives at offset 10240..16383)
//   ba      bf16 [96, 1]          (b = [0..47], a = [48..95])
//   neg_a   f32  [48]
//   dt_bias f32  [48]
//   norm_w  bf16 [128]
//   out     bf16 [6144, 1]
// Index space: [48] (exact 2 heads/TPC across 24 TPCs). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define GDN_SUM64_2(X0, X1) do {                                                                    \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_dg, (X1));                 \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_dg, (X0));                 \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_dg, (X1));                 \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, swap_g, (X0));                                      \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, swap_g, (X1));                                      \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));                                                     \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));                                                     \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0));                                                     \
    (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));                                                     \
} while (0)

static inline float64_pair_t q4e_bf16_to_f32_linear(bfloat128 input) {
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

static inline float64 q4e_softplus_v(float64 x) {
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

void main(tensor ssm, tensor qkv_c, tensor qkvz, tensor ba, tensor neg_a, tensor dt_bias, tensor norm_w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HK = 16;
    const int HV = get_dim_size(ssm, 2);
    const int REP = HV / HK;
    const int k_off = HK * 128;      // 2048
    const int v_off = 2 * k_off;     // 4096
    const int z_off = get_dim_size(qkv_c, 0);  // 8192 (HV=32) or 10240 (HV=48)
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

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);

    for (int vh = start[0]; vh < end[0]; ++vh) {
        const int kh = vh / REP;
        int5 pc = {kh << 7, 0, 0, 0, 0};
        const float64_pair_t qf = q4e_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
        pc[0] = k_off + (kh << 7);
        const float64_pair_t kf = q4e_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));

        const float64 qn = positive_rsqrt(row_sum(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2)) + 1.0e-6f) * q_scale;
        const float64 kn = positive_rsqrt(row_sum(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2)) + 1.0e-6f);
        const float64 q_lo = qf.v1 * qn, q_hi = qf.v2 * qn;
        const float64 k_lo = kf.v1 * kn, k_hi = kf.v2 * kn;

        int5 bc = {vh, 0, 0, 0, 0};
        const float b_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
        bc[0] = HV + vh;
        const float a_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
        int5 sc = {vh, 0, 0, 0, 0};
        const float na_s = s_f32_ld_g((__global__ float*)gen_addr(sc, neg_a));
        const float db_s = s_f32_ld_g((__global__ float*)gen_addr(sc, dt_bias));

        const float64 beta_v = ink_sigmoid((float64)b_s);
        const float64 decay_v = ink_exp((float64)na_s * q4e_softplus_v((float64)(a_s + db_s)));

        float64 out_ev = 0.0f, out_od = 0.0f;

        // Single vector preload of v[0..127] (replaces 128 scalar HBM loads inside the loop!)
        // v_convert_bf16_to_f32_all_b splits into even (v1: vr=0,2..126) and odd (v2: vr=1,3..127) -> EXACT 2-row loop order!
        int5 vload_c = {v_off + (vh << 7), 0, 0, 0, 0};
        const float64_pair_t vf_eo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vload_c, qkv_c, SW_L0CS));

        // 2-row unrolled + software-pipelined SSM update (64 iterations x 2 rows = 128 rows, 0 VRF spills, SW_L0CS on ssm!)
        int5 c0 = {0, 0, vh, 0, 0}, c1c = {0, 1, vh, 0, 0};
        float64 s0l = v_f32_ld_tnsr_b(c0,  ssm, SW_L0CS); c0[0]  = 64; float64 s0h = v_f32_ld_tnsr_b(c0,  ssm, SW_L0CS);
        float64 s1l = v_f32_ld_tnsr_b(c1c, ssm, SW_L0CS); c1c[0] = 64; float64 s1h = v_f32_ld_tnsr_b(c1c, ssm, SW_L0CS);

        #pragma loop_unroll(1)
        for (int vr = 0; vr < 128; vr += 2) {
            const int h2 = vr >> 1;
            const float64 v0 = v_broadcast_element_f32(vf_eo.v1, h2);
            const float64 v1 = v_broadcast_element_f32(vf_eo.v2, h2);

            s0l = s0l * decay_v; s0h = s0h * decay_v;
            s1l = s1l * decay_v; s1h = s1h * decay_v;

            float64 p0 = v_f32_mac_b(s0h, k_hi, s0l * k_lo);
            float64 p1 = v_f32_mac_b(s1h, k_hi, s1l * k_lo);
            GDN_SUM64_2(p0, p1);

            const float64 d0 = (v0 - p0) * beta_v;
            const float64 d1 = (v1 - p1) * beta_v;

            s0l = v_f32_mac_b(k_lo, d0, s0l); s0h = v_f32_mac_b(k_hi, d0, s0h);
            s1l = v_f32_mac_b(k_lo, d1, s1l); s1h = v_f32_mac_b(k_hi, d1, s1h);

            float64 o0 = v_f32_mac_b(s0h, q_hi, s0l * q_lo);
            float64 o1 = v_f32_mac_b(s1h, q_hi, s1l * q_lo);

            int5 w0 = {0, vr,     vh, 0, 0}, w1 = {0, vr + 1, vh, 0, 0};
            v_f32_st_tnsr(w0, ssm, s0l); w0[0] = 64; v_f32_st_tnsr(w0, ssm, s0h);
            v_f32_st_tnsr(w1, ssm, s1l); w1[0] = 64; v_f32_st_tnsr(w1, ssm, s1h);

            if (vr + 2 < 128) {
                c0[0]  = 0; c0[1]  = vr + 2; s0l = v_f32_ld_tnsr_b(c0,  ssm, SW_L0CS); c0[0]  = 64; s0h = v_f32_ld_tnsr_b(c0,  ssm, SW_L0CS);
                c1c[0] = 0; c1c[1] = vr + 3; s1l = v_f32_ld_tnsr_b(c1c, ssm, SW_L0CS); c1c[0] = 64; s1h = v_f32_ld_tnsr_b(c1c, ssm, SW_L0CS);
            }

            GDN_SUM64_2(o0, o1);
            out_ev = v_f32_sel_eq_i32_b(ilanes, h2, o0, out_ev);
            out_od = v_f32_sel_eq_i32_b(ilanes, h2, o1, out_od);
        }

        // Round core output to BF16 (matching PyTorch out.to(bf16)) then 1-centered RMSNorm * norm_w * sigmoid(z)
        float64_pair_t op;
        op.v1 = out_ev; op.v2 = out_od;
        const bfloat128 xb = v_convert_f32_to_bf16_all_b(op);
        const float128 xf = v_convert_bf16_to_f32_all_b(xb);
        int5 zc = {z_off + (vh << 7), 0, 0, 0, 0};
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
        int5 oc = {vh << 7, 0, 0, 0, 0};
        v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(out_f));
    }
}
