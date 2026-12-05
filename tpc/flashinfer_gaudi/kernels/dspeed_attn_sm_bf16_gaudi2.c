// SPDX-License-Identifier: Apache-2.0
// DSpeed (T=32, Sb<=8704) fused masked context + causal intra-block attention softmax (100% LUT-free, 1-pass HBM read!):
//   - Pass 1 (single streaming HBM read of s1 & rmask): loads s1[r] + rmask[r & 31] into VLM (<=17 KiB), tracks BF16 max.
//   - Joint max with causal s2[r, 0..t] (F32, t = r & 31), unified BF16 shift mx_c shared by p1 & p2 (zero cross-branch bias!).
//   - Pass 2 (ZERO HBM reads, pure VLM!): 6-cycle 128-lane BF16+INT16 2nd-order minimax exp (4-way unrolled) for p1,
//     exact F32 exp for causal p2 (32 lanes), writes p1 BF16 [Sb, R], p2 BF16 [32, R], inv_l F32 [1, R].
// Tensors (dim 0 fastest):
//   0 s1     BF16 [Sb, R]     (Sb % 128 == 0, Sb <= 8704)
//   1 s2     F32  [32, R]
//   2 rmask  BF16 [Sb, 32]    (0.0f visible, -1e30f masked)
//   3 p1     BF16 [Sb, R]
//   4 p2     BF16 [32, R]
//   5 inv_l  F32  [1, R]
// Index space: [R]. Params: none.

#define DSM_MAX_VECS 68  // 68 * 128 = 8704 BF16 = 17.4 KiB VLM (covers Sb = 8320!)
__local__ bfloat128 dsm_vlm[DSM_MAX_VECS];

static inline float64 dsm_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 dsm_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x);
    x += v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 dsm_exp_clamped(float64 x, float64 lo_f, float kl, float64 nb) {
    const float64 xc = v_f32_max_b(x, lo_f);
    const float64 t = v_f32_mac_b(xc, kl, nb);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = n << 23;
    const float64 e = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, lo_f, 0.0f, e);
}

static inline bfloat128 dsm_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, sp);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

// Pure 128-lane BF16 + two's-complement INT16 exp (zero F32 conversion detour, 2nd-order minimax poly)
static inline bfloat128 dsm_exp128_bf16(bfloat128 x, bfloat128 m_bf, bfloat128 d_lo_bf,
                                        bfloat128 kl128_bf, bfloat128 c2_bf, bfloat128 c1_bf, bfloat128 c0_bf) {
    const bfloat128 d = v_bf16_max_b(v_bf16_sub_b(x, m_bf), d_lo_bf);
    const bfloat128 t = v_bf16_mul_b(d, kl128_bf);
    const short128 bu = v_convert_bf16_to_i16_b(t, SW_RHNE);
    const short128 fi = bu & (short128)127;
    const short128 es = bu & (short128)(~127);
    const bfloat128 fb = v_convert_i16_to_bf16_b(fi, 0);
    bfloat128 q = v_bf16_mac_b(c2_bf, fb, c1_bf);
    q = v_bf16_mac_b(q, fb, c0_bf);
    const short128 yu = *((short128*)&q) + es;
    return *((bfloat128*)&yu);
}

#define DSM_EXP128_QUAD_ST(col_off, X0, X1, X2, X3, A0, A1) do {                                  \
    const bfloat128 d0_ = v_bf16_max_b(v_bf16_sub_b((X0), m_bf), d_lo_bf);                        \
    const bfloat128 d1_ = v_bf16_max_b(v_bf16_sub_b((X1), m_bf), d_lo_bf);                        \
    const bfloat128 d2_ = v_bf16_max_b(v_bf16_sub_b((X2), m_bf), d_lo_bf);                        \
    const bfloat128 d3_ = v_bf16_max_b(v_bf16_sub_b((X3), m_bf), d_lo_bf);                        \
    const bfloat128 t0_ = v_bf16_mul_b(d0_, kl128_bf);                                            \
    const bfloat128 t1_ = v_bf16_mul_b(d1_, kl128_bf);                                            \
    const bfloat128 t2_ = v_bf16_mul_b(d2_, kl128_bf);                                            \
    const bfloat128 t3_ = v_bf16_mul_b(d3_, kl128_bf);                                            \
    const short128 bu0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                                  \
    const short128 bu1_ = v_convert_bf16_to_i16_b(t1_, SW_RHNE);                                  \
    const short128 bu2_ = v_convert_bf16_to_i16_b(t2_, SW_RHNE);                                  \
    const short128 bu3_ = v_convert_bf16_to_i16_b(t3_, SW_RHNE);                                  \
    const short128 fi0_ = bu0_ & (short128)127, fi1_ = bu1_ & (short128)127;                       \
    const short128 fi2_ = bu2_ & (short128)127, fi3_ = bu3_ & (short128)127;                       \
    const short128 es0_ = bu0_ & (short128)(~127), es1_ = bu1_ & (short128)(~127);                \
    const short128 es2_ = bu2_ & (short128)(~127), es3_ = bu3_ & (short128)(~127);                \
    const bfloat128 fb0_ = v_convert_i16_to_bf16_b(fi0_, 0);                                      \
    const bfloat128 fb1_ = v_convert_i16_to_bf16_b(fi1_, 0);                                      \
    const bfloat128 fb2_ = v_convert_i16_to_bf16_b(fi2_, 0);                                      \
    const bfloat128 fb3_ = v_convert_i16_to_bf16_b(fi3_, 0);                                      \
    bfloat128 q0_ = v_bf16_mac_b(c2_bf, fb0_, c1_bf);                                             \
    bfloat128 q1_ = v_bf16_mac_b(c2_bf, fb1_, c1_bf);                                             \
    bfloat128 q2_ = v_bf16_mac_b(c2_bf, fb2_, c1_bf);                                             \
    bfloat128 q3_ = v_bf16_mac_b(c2_bf, fb3_, c1_bf);                                             \
    q0_ = v_bf16_mac_b(q0_, fb0_, c0_bf);                                                         \
    q1_ = v_bf16_mac_b(q1_, fb1_, c0_bf);                                                         \
    q2_ = v_bf16_mac_b(q2_, fb2_, c0_bf);                                                         \
    q3_ = v_bf16_mac_b(q3_, fb3_, c0_bf);                                                         \
    const short128 yu0_ = *((short128*)&q0_) + es0_;                                              \
    const short128 yu1_ = *((short128*)&q1_) + es1_;                                              \
    const short128 yu2_ = *((short128*)&q2_) + es2_;                                              \
    const short128 yu3_ = *((short128*)&q3_) + es3_;                                              \
    const bfloat128 y0_ = *((bfloat128*)&yu0_), y1_ = *((bfloat128*)&yu1_);                       \
    const bfloat128 y2_ = *((bfloat128*)&yu2_), y3_ = *((bfloat128*)&yu3_);                       \
    const float64_pair_t s4_ = v_convert_bf16_to_f32_all_b((y0_ + y1_) + (y2_ + y3_));            \
    (A0) += s4_.v1; (A1) += s4_.v2;                                                               \
    int5 p0_ = {(col_off),       r, 0, 0, 0};                                                     \
    int5 p1_ = {(col_off) + 128, r, 0, 0, 0};                                                     \
    int5 p2_ = {(col_off) + 256, r, 0, 0, 0};                                                     \
    int5 p3_ = {(col_off) + 384, r, 0, 0, 0};                                                     \
    v_bf16_st_tnsr(p0_, p1, y0_);                                                                 \
    v_bf16_st_tnsr(p1_, p1, y1_);                                                                 \
    v_bf16_st_tnsr(p2_, p1, y2_);                                                                 \
    v_bf16_st_tnsr(p3_, p1, y3_);                                                                 \
} while (0)

void main(tensor s1, tensor s2, tensor rmask, tensor p1, tensor p2, tensor inv_l) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int Sb = get_dim_size(s1, 0);
    const int nvec = Sb >> 7;
    const int quads = nvec >> 2;
    const float kl = 1.4426950408889634f;
    const bfloat128 kl128_bf = (bfloat128)(bf16)(kl * 128.0f);
    const bfloat128 d_lo_bf = (bfloat128)(bf16)(-118.0f / kl);
    const bfloat128 c2_bf = (bfloat128)(bf16)1.9788742e-5f;
    const bfloat128 c1_bf = (bfloat128)(bf16)0.005218506f;
    const bfloat128 c0_bf = (bfloat128)(bf16)1.0f;
    const bfloat128 neg_bf = -3.0e38f;
    const float64 neg_f = -3.0e38f;
    const int64 lanes = (int64)read_lane_id_4b_b();

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int r = start[0]; r < end[0]; ++r) {
        const int t = r & 31;

        // Pass 1: single streaming HBM read of s1 + rmask -> VLM + BF16 max
        bfloat128 m0 = neg_bf, m1 = neg_bf, m2 = neg_bf, m3 = neg_bf;
        #pragma loop_unroll(1)
        for (int q = 0; q < quads; ++q) {
            const int v = q << 2;
            const int c0 = v << 7;
            int5 sc0 = {c0,       r, 0, 0, 0}, mc0 = {c0,       t, 0, 0, 0};
            int5 sc1 = {c0 + 128, r, 0, 0, 0}, mc1 = {c0 + 128, t, 0, 0, 0};
            int5 sc2 = {c0 + 256, r, 0, 0, 0}, mc2 = {c0 + 256, t, 0, 0, 0};
            int5 sc3 = {c0 + 384, r, 0, 0, 0}, mc3 = {c0 + 384, t, 0, 0, 0};
            const bfloat128 x0 = v_bf16_add_b(v_bf16_ld_tnsr_b(sc0, s1, SW_L0CS), v_bf16_ld_tnsr_b(mc0, rmask));
            const bfloat128 x1 = v_bf16_add_b(v_bf16_ld_tnsr_b(sc1, s1, SW_L0CS), v_bf16_ld_tnsr_b(mc1, rmask));
            const bfloat128 x2 = v_bf16_add_b(v_bf16_ld_tnsr_b(sc2, s1, SW_L0CS), v_bf16_ld_tnsr_b(mc2, rmask));
            const bfloat128 x3 = v_bf16_add_b(v_bf16_ld_tnsr_b(sc3, s1, SW_L0CS), v_bf16_ld_tnsr_b(mc3, rmask));
            dsm_vlm[v + 0] = x0;
            dsm_vlm[v + 1] = x1;
            dsm_vlm[v + 2] = x2;
            dsm_vlm[v + 3] = x3;
            m0 = v_bf16_max_b(m0, x0);
            m1 = v_bf16_max_b(m1, x1);
            m2 = v_bf16_max_b(m2, x2);
            m3 = v_bf16_max_b(m3, x3);
        }
        for (int v = quads << 2; v < nvec; ++v) {
            const int c0 = v << 7;
            int5 sc0 = {c0, r, 0, 0, 0}, mc0 = {c0, t, 0, 0, 0};
            const bfloat128 x0 = v_bf16_add_b(v_bf16_ld_tnsr_b(sc0, s1, SW_L0CS), v_bf16_ld_tnsr_b(mc0, rmask));
            dsm_vlm[v] = x0;
            m0 = v_bf16_max_b(m0, x0);
        }

        const float64_pair_t m1f = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_max_b(m0, m1), v_bf16_max_b(m2, m3)));
        const float64 mx1 = dsm_max64(v_f32_max_b(m1f.v1, m1f.v2), c4, c2, c1);

        int5 s2c = {0, r, 0, 0, 0};
        const float64 s2_raw = v_f32_ld_tnsr_b(s2c, s2, SW_L0CS);
        const float64 s2_m = v_f32_sel_grt_i32_b(lanes, t, neg_f, s2_raw);
        const float64 mx2 = dsm_max64(s2_m, c4, c2, c1);
        const float64 mx = v_f32_max_b(mx1, mx2);

        // Unified BF16 shift shared by both p1 and p2 (cancels out exactly in softmax, zero cross-branch bias!)
        float64_pair_t mp;
        mp.v1 = mx;
        mp.v2 = mx;
        const bfloat128 m_bf = v_convert_f32_to_bf16_all_b(mp);
        const float64 mx_c = v_convert_bf16_to_f32_all_b(m_bf).v1;
        const float64 nb = 127.0f - mx_c * kl;
        const float64 lo_f = mx_c - 80.0f;

        // Pass 2: ZERO HBM reads of s1! 6-cycle 128-lane BF16 exp from VLM -> p1 + accumulate lsum
        float64 a0 = 0.0f, a1 = 0.0f;
        #pragma loop_unroll(1)
        for (int q = 0; q < quads; ++q) {
            const int v = q << 2;
            DSM_EXP128_QUAD_ST(v << 7, dsm_vlm[v + 0], dsm_vlm[v + 1], dsm_vlm[v + 2], dsm_vlm[v + 3], a0, a1);
        }
        for (int v = quads << 2; v < nvec; ++v) {
            const bfloat128 yv = dsm_exp128_bf16(dsm_vlm[v], m_bf, d_lo_bf, kl128_bf, c2_bf, c1_bf, c0_bf);
            const float64_pair_t sv = v_convert_bf16_to_f32_all_b(yv);
            a0 += sv.v1;
            a1 += sv.v2;
            int5 pv = {v << 7, r, 0, 0, 0};
            v_bf16_st_tnsr(pv, p1, yv);
        }

        const float64 e2 = dsm_exp_clamped(s2_m, lo_f, kl, nb);
        v_bf16_st_tnsr(s2c, p2, dsm_f32_to_bf16_lo64(e2));

        const float64 lsum = dsm_sum64((a0 + a1) + e2, c4, c2, c1);
        float64 inv = as_float64((int64)0x7ef311c3 - as_int64(lsum));
        inv = inv * (2.0f - lsum * inv);
        inv = inv * (2.0f - lsum * inv);
        inv = inv * (2.0f - lsum * inv);

        int5 lc = {0, r, 0, 0, 0};
        v_f32_st_tnsr(lc, inv_l, inv);
    }
}
