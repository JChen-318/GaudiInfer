// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Balanced 24-TPC 2-Row SWP GDN SSM Update (HV=32, HK=16, DK=DV=128)!
// Ultra-compact <=9 KiB .text (well inside 16 KiB TPC L0 I-Cache!) + ZERO VRF spills!
//   - Pass 0: tid=0..23 computes full head vh=tid (128 rows) -> out_raw[vh*128..vh*128+127] (exact 256B line)
//   - Pass 1: tid=0..23 computes 1/3 of head vh=24+(tid/3) (42, 42, or 44 rows -> max 172 rows/TPC vs 256!)
//             and writes non-overlapping lanes (0x0000 elsewhere) to part_buf[part, k] (exact 256B line!)
//   - Downstream q4m_gdn_norm_sig_q8_f8s merges heads 24..31 with 2 bitwise-ORs and fuses RMSNorm+sigmoid+FP8 quant!
// Tensors (dim 0 fastest):
//   0: ssm      f32  [128, 128, 32]   (mutated in-place)
//   1: qkv_c    bf16 [8192, 1]
//   2: ba       bf16 [64, 1]
//   3: neg_a    f32  [32]
//   4: dt_bias  f32  [32]
//   5: out_raw  bf16 [4096, 1]
//   6: part_buf bf16 [128, 3, 8]
// Index space: [24] (exact 1 work item/TPC). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define Q4GSSM_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define Q4GSSM_SWAP_G (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define Q4GSSM_SUM64_2(X0, X1) do {                                                                 \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, Q4GSSM_ALL_DG, (X0));          \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, Q4GSSM_ALL_DG, (X1));          \
    (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, Q4GSSM_ALL_DG, (X0));          \
    (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, Q4GSSM_ALL_DG, (X1));          \
    (X0) += v_f32_mov_group_b((X0), 0xffffffff, Q4GSSM_SWAP_G, (X0));                               \
    (X1) += v_f32_mov_group_b((X1), 0xffffffff, Q4GSSM_SWAP_G, (X1));                               \
    (X0) += v_f32_shuffle_b((X0), c4, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c4, 0, (X1));         \
    (X0) += v_f32_shuffle_b((X0), c2, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c2, 0, (X1));         \
    (X0) += v_f32_shuffle_b((X0), c1, 0, (X0)); (X1) += v_f32_shuffle_b((X1), c1, 0, (X1));         \
} while (0)

static inline float64_pair_t q4gssm_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t u;
    u.v1 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    u.v2 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 fg = u.v1;
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 1, 2, MkWr(1, 1), u.v1);
    u.v1 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u.v1);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 2, 0, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(u.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), u.v2);
    u.v2 = v_bf16_mov_dual_group_b(fg,   0xFFFFFFFF, 3, 2, MkWr(1, 1), u.v2);
    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(u.v1);
    const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(u.v2);
    float64_pair_t r = {f1.v1, f2.v1};
    return r;
}

static inline float64 q4gssm_softplus_v(float64 x) {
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

void main(tensor ssm, tensor qkv_c, tensor ba, tensor neg_a, tensor dt_bias, tensor out_raw, tensor part_buf)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;

    const int k_p1    = tid / 3;
    const int part_p1 = tid - k_p1 * 3;
    const int vr0_p1  = (part_p1 == 0) ? 0  : ((part_p1 == 1) ? 42 : 84);
    const int vr1_p1  = (part_p1 == 0) ? 42 : ((part_p1 == 1) ? 84 : 128);

    #pragma loop_unroll(1)
    for (int pass = 0; pass < 2; ++pass) {
        const int vh  = (pass == 0) ? tid : (24 + k_p1);
        const int vr0 = (pass == 0) ? 0   : vr0_p1;
        const int vr1 = (pass == 0) ? 128 : vr1_p1;
        const int kh  = vh >> 1;

        // Compute beta_v & decay_v FIRST while VRF is empty -> ZERO VRF spills!
        int5 bc = {vh, 0, 0, 0, 0};
        const float b_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
        bc[0] = 32 + vh;
        const float a_s = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(bc, ba));
        int5 sc = {vh, 0, 0, 0, 0};
        const float na_s = s_f32_ld_g((__global__ float*)gen_addr(sc, neg_a));
        const float db_s = s_f32_ld_g((__global__ float*)gen_addr(sc, dt_bias));
        const float64 beta_v  = ink_sigmoid((float64)b_s);
        const float64 decay_v = ink_exp((float64)na_s * q4gssm_softplus_v((float64)(a_s + db_s)));

        int5 pc = {kh << 7, 0, 0, 0, 0};
        const float64_pair_t qf = q4gssm_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));
        pc[0] = 2048 + (kh << 7);
        const float64_pair_t kf = q4gssm_bf16_to_f32_linear(v_bf16_ld_tnsr_b(pc, qkv_c));

        const float64 qn = positive_rsqrt(row_sum(v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2)) + 1.0e-6f) * 0.08838834764831845f;
        const float64 kn = positive_rsqrt(row_sum(v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2)) + 1.0e-6f);
        const float64 q_lo = qf.v1 * qn, q_hi = qf.v2 * qn;
        const float64 k_lo = kf.v1 * kn, k_hi = kf.v2 * kn;

        const uint64 lanes  = read_lane_id_4b_b();
        const int64  ilanes = (int64)lanes;
        const uint64 l8     = lanes & 7u;
        const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4   = *((uchar256*)&c4u);
        const uchar256 c2   = *((uchar256*)&c2u);
        const uchar256 c1   = *((uchar256*)&c1u);

        int5 vlc = {4096 + (vh << 7), 0, 0, 0, 0};
        const float64_pair_t vf_eo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vlc, qkv_c, SW_L0CS));

        // 3-deep SWP ring (2 KiB = 4 rows in flight per TPC = 48 KiB across 24 TPCs, branchless clamped prefetch!)
        int5 rc = {0, vr0, vh, 0, 0};
        float64 s0l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; float64 s0h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);
        rc[0] = 0; rc[1] = vr0 + 1;
        float64 s1l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; float64 s1h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);
        rc[0] = 0; rc[1] = vr0 + 2;
        float64 n0l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; float64 n0h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);
        rc[0] = 0; rc[1] = vr0 + 3;
        float64 n1l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; float64 n1h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);

        float64 out_ev = 0.0f, out_od = 0.0f;
        #pragma loop_unroll(1)
        for (int vr = vr0; vr < vr1; vr += 2) {
            int nr = vr + 4;
            if (nr >= vr1) nr = vr1 - 2;
            rc[0] = 0; rc[1] = nr;
            const float64 m0l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; const float64 m0h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);
            rc[0] = 0; rc[1] = nr + 1;
            const float64 m1l = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS); rc[0] = 64; const float64 m1h = v_f32_ld_tnsr_b(rc, ssm, SW_L0CS);

            const int h2 = vr >> 1;
            const float64 v0 = v_broadcast_element_f32(vf_eo.v1, h2);
            const float64 v1 = v_broadcast_element_f32(vf_eo.v2, h2);

            s0l = s0l * decay_v; s0h = s0h * decay_v;
            s1l = s1l * decay_v; s1h = s1h * decay_v;

            float64 p0 = v_f32_mac_b(s0h, k_hi, s0l * k_lo);
            float64 p1 = v_f32_mac_b(s1h, k_hi, s1l * k_lo);
            Q4GSSM_SUM64_2(p0, p1);

            const float64 d0 = (v0 - p0) * beta_v;
            const float64 d1 = (v1 - p1) * beta_v;

            s0l = v_f32_mac_b(k_lo, d0, s0l); s0h = v_f32_mac_b(k_hi, d0, s0h);
            s1l = v_f32_mac_b(k_lo, d1, s1l); s1h = v_f32_mac_b(k_hi, d1, s1h);

            float64 o0 = v_f32_mac_b(s0h, q_hi, s0l * q_lo);
            float64 o1 = v_f32_mac_b(s1h, q_hi, s1l * q_lo);

            int5 wc = {0, vr, vh, 0, 0};
            v_f32_st_tnsr(wc, ssm, s0l); wc[0] = 64; v_f32_st_tnsr(wc, ssm, s0h);
            wc[0] = 0; wc[1] = vr + 1;
            v_f32_st_tnsr(wc, ssm, s1l); wc[0] = 64; v_f32_st_tnsr(wc, ssm, s1h);

            Q4GSSM_SUM64_2(o0, o1);
            out_ev = v_f32_sel_eq_i32_b(ilanes, h2, o0, out_ev);
            out_od = v_f32_sel_eq_i32_b(ilanes, h2, o1, out_od);

            s0l = n0l; s0h = n0h; s1l = n1l; s1h = n1h;
            n0l = m0l; n0h = m0h; n1l = m1l; n1h = m1h;
        }

        float64_pair_t op = {out_ev, out_od};
        const bfloat128 xb = v_convert_f32_to_bf16_all_b(op);
        if (pass == 0) {
            int5 oc = {tid << 7, 0, 0, 0, 0};
            v_bf16_st_tnsr(oc, out_raw, xb);
        } else {
            int5 oc = {0, part_p1, k_p1, 0, 0};
            v_bf16_st_tnsr(oc, part_buf, xb);
        }
    }
}
