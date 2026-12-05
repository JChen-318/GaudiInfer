// SPDX-License-Identifier: Apache-2.0
// g2e: ULTRA-FAST fused GDN prefill decay + mask + 4-DG SIMULTANEOUS EXACT 16x16 inverse X_16 = (I + A_16)^{-1} for C_chunk == 64!
// Key breakthroughs:
//  1) Exact F32 (G[t] - G[u]) -> packed into 2 bfloat128 -> 128-lane native BF16 degree-3 exp2 (2x fewer exp2 ops, ZERO spills!).
//  2) Immediately folds a01 = sel(a0, a1) before computing a2, a3 -> kills ALL VRF spills in Phase 1!
//  3) Merges the 4 diagonal 16x16 blocks of rows (2p, 2p+1) into ONE bfloat128 -> ONLY 8 BF16->F32 unpacks per bv (4x fewer!).
//  4) Runs ONE 4-DG simultaneous 16x16 forward-substitution solving ALL FOUR 16x16 blocks in parallel (120 MACs total vs 224!).
//  5) Packs X_16 rows ONCE into BF16 (ONLY 4 pair-packs vs 16!) and masks each DG in 1 cycle -> writes standard [BV, 64, 64] layout!
//
// Inputs (TPC dim 0 fastest):
//   kk   [128, 32, N * HK] bf16
//   qk   [128, 32, N * HK] bf16
//   cum  [64, N * HV]      f32
//   bt   [64, N * HV]      f32
// Outputs (8 tensors, identical ABI):
//   a_out  [128, 32, N * HV] bf16
//   x8_out [128, 32, N * HV] bf16  (EXACT 16x16 block-diagonal (I + A_16)^{-1} ready for Doubling sz=16,32!)
//   p_out  [128, 32, N * HV] bf16
//   ws_out [64, N * HV]      bf16
//   gm_out [64, N * HV]      bf16
//   tl_out [64, N * HV]      bf16
//   bt_out [64, N * HV]      bf16
//   gl_out [1, 1, N * HV]    f32
// Index space: [N * HV].

__local__ float64   dp_na[16];  // 4 KiB VLM: 4-DG packed -A_16 rows 0..15
__local__ float64   dp_xv[16];  // 4 KiB VLM: 4-DG packed X_16 rows 0..15
__local__ uchar256  dp_sh[16];  // 4 KiB VLM: 0x80..0x87 (Group 0) + 0xa0..0xa7 (Group 1)
__local__ ushort128 dp_u[3];    // 768 B VLM: u128, hi_bit, u_blk16 (frees 3 persistent VRF regs!)
__local__ uint64    dp_l[2];    // 512 B VLM: lanes, lane16 (frees 2 persistent VRF regs!)
__local__ bfloat128 dp_a01;     // 256 B VLM: stage a01 across second DP_CALC_2PAIRS_BF16 -> ZERO VRF spills!

static inline float64 exp_vec_f32(float64 x) {
    const float64 xc = v_f32_max_b(x, -87.0f);
    const float64 t = xc * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = (n + 127) << 23;
    const float64 r = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, -87.0f, 0.0f, r);
}

static inline bfloat128 f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

// 2-way interleaved (lo0,hi0), (lo1,hi1) -> 2 linear bfloat128 (ZERO pack stalls!)
#define DP_F32_PAIR2_TO_BF16(LO0, HI0, LO1, HI1, OUT0, OUT1) do {                                  \
        const bfloat128 s0_ = v_convert_f32_to_bf16_b((LO0), 0, SW_RHNE, (bfloat128)0);            \
        const bfloat128 s1_ = v_convert_f32_to_bf16_b((HI0), 0, SW_RHNE, (bfloat128)0);            \
        const bfloat128 s2_ = v_convert_f32_to_bf16_b((LO1), 0, SW_RHNE, (bfloat128)0);            \
        const bfloat128 s3_ = v_convert_f32_to_bf16_b((HI1), 0, SW_RHNE, (bfloat128)0);            \
        bfloat128 p0_ = v_bf16_pack_b(s0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);                \
        bfloat128 p1_ = v_bf16_pack_b(s1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);                \
        bfloat128 p2_ = v_bf16_pack_b(s2_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);                \
        bfloat128 p3_ = v_bf16_pack_b(s3_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);                \
        p0_ = v_bf16_pack_b(s0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                   \
        p1_ = v_bf16_pack_b(s1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                   \
        p2_ = v_bf16_pack_b(s2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                   \
        p3_ = v_bf16_pack_b(s3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                   \
        p0_ = v_bf16_mov_dual_group_pack_b(p0_, SW_PACK21, (bfloat128)0);                          \
        p1_ = v_bf16_mov_dual_group_pack_b(p1_, SW_PACK21, (bfloat128)0);                          \
        p2_ = v_bf16_mov_dual_group_pack_b(p2_, SW_PACK21, (bfloat128)0);                          \
        p3_ = v_bf16_mov_dual_group_pack_b(p3_, SW_PACK21, (bfloat128)0);                          \
        p0_ = v_bf16_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                     \
        p2_ = v_bf16_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                     \
        (OUT0) = v_bf16_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                  \
        (OUT1) = v_bf16_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                  \
    } while (0)

static inline bfloat128 bcast_f32_pair_bf16(float64 b0, float64 b1, ushort128 hi_bit) {
    const float64_pair_t p0 = {b0, b0}, p1 = {b1, b1};
    return v_bf16_sel_eq_u16_b(hi_bit, (unsigned short)0,
                               v_convert_f32_to_bf16_all_b(p0),
                               v_convert_f32_to_bf16_all_b(p1));
}

// Exact natural-order BF16 -> F32 unpack (cols 0..63 -> .v1, cols 64..127 -> .v2)
static inline float64_pair_t dp_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first  = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result = {first.v1, second.v1};
    return result;
}

// Compute 2 arbitrary row-pairs: exact F32 (G[t] - G[u]) -> 128-lane native BF16 degree-3 exp2 (ZERO VRF spills!)
#define DP_CALC_2PAIRS_BF16(PR0, T0, PR1, T1, A_OUT0, A_OUT1) do {                                 \
        int5 kc0_ = {0, (PR0), bk, 0, 0}, kc1_ = {0, (PR1), bk, 0, 0};                             \
        const bfloat128 qk_p0_ = v_bf16_ld_tnsr_b(kc0_, qk, SW_L0CS);                              \
        const bfloat128 qk_p1_ = v_bf16_ld_tnsr_b(kc1_, qk, SW_L0CS);                              \
        const bfloat128 kk_p0_ = v_bf16_ld_tnsr_b(kc0_, kk, SW_L0CS);                              \
        const bfloat128 kk_p1_ = v_bf16_ld_tnsr_b(kc1_, kk, SW_L0CS);                              \
        const uint64 lanes_ = dp_l[0];                                                             \
        const float64 Gt0_ = v_broadcast_element_f32(G_vec, (T0));                                 \
        const float64 Gt1_ = v_broadcast_element_f32(G_vec, (T0) + 1);                             \
        const float64 Gt2_ = v_broadcast_element_f32(G_vec, (T1));                                 \
        const float64 Gt3_ = v_broadcast_element_f32(G_vec, (T1) + 1);                             \
        const float64 arg0_ = v_f32_max_b(v_f32_sel_leq_u32_b(lanes_, (uint64)(T0),       Gt0_ - G_vec, -86.0f), -86.0f); \
        const float64 arg1_ = v_f32_max_b(v_f32_sel_leq_u32_b(lanes_, (uint64)((T0) + 1), Gt1_ - G_vec, -86.0f), -86.0f); \
        const float64 arg2_ = v_f32_max_b(v_f32_sel_leq_u32_b(lanes_, (uint64)(T1),       Gt2_ - G_vec, -86.0f), -86.0f); \
        const float64 arg3_ = v_f32_max_b(v_f32_sel_leq_u32_b(lanes_, (uint64)((T1) + 1), Gt3_ - G_vec, -86.0f), -86.0f); \
        bfloat128 df0_, df1_;                                                                      \
        DP_F32_PAIR2_TO_BF16(arg0_, arg1_, arg2_, arg3_, df0_, df1_);                              \
        const bfloat128 et0_ = df0_ * (bfloat128)(bf16)1.44269504f;                                \
        const bfloat128 et1_ = df1_ * (bfloat128)(bf16)1.44269504f;                                \
        const short128 en0_ = v_convert_bf16_to_i16_b(et0_, SW_RHNE);                              \
        const short128 en1_ = v_convert_bf16_to_i16_b(et1_, SW_RHNE);                              \
        const bfloat128 ef0_ = et0_ - v_convert_i16_to_bf16_b(en0_, 0);                            \
        const bfloat128 ef1_ = et1_ - v_convert_i16_to_bf16_b(en1_, 0);                            \
        bfloat128 ep0_ = v_bf16_mac_b((bfloat128)(bf16)0.05550411f, ef0_, (bfloat128)(bf16)0.24022651f); \
        bfloat128 ep1_ = v_bf16_mac_b((bfloat128)(bf16)0.05550411f, ef1_, (bfloat128)(bf16)0.24022651f); \
        ep0_ = v_bf16_mac_b(ep0_, ef0_, (bfloat128)(bf16)0.69314718f);                             \
        ep1_ = v_bf16_mac_b(ep1_, ef1_, (bfloat128)(bf16)0.69314718f);                             \
        ep0_ = v_bf16_mac_b(ep0_, ef0_, (bfloat128)(bf16)1.0f);                                    \
        ep1_ = v_bf16_mac_b(ep1_, ef1_, (bfloat128)(bf16)1.0f);                                    \
        const short128 es0_ = (en0_ + (short128)127) << 7, es1_ = (en1_ + (short128)127) << 7;     \
        const bfloat128 d_p0_ = v_bf16_sel_leq_bf16_b(df0_, (bfloat128)(bf16)(-85.5f), (bfloat128)(bf16)0.0f, ep0_ * (*((const bfloat128*)&es0_))); \
        const bfloat128 d_p1_ = v_bf16_sel_leq_bf16_b(df1_, (bfloat128)(bf16)(-85.5f), (bfloat128)(bf16)0.0f, ep1_ * (*((const bfloat128*)&es1_))); \
        int5 oc0_ = {0, (PR0), bv, 0, 0}, oc1_ = {0, (PR1), bv, 0, 0};                             \
        v_bf16_st_tnsr(oc0_, p_out, d_p0_ * qk_p0_);                                               \
        v_bf16_st_tnsr(oc1_, p_out, d_p1_ * qk_p1_);                                               \
        const ushort128 hi_bit_ = dp_u[1], u128_ = dp_u[0];                                        \
        const bfloat128 Bt_p0_ = bcast_f32_pair_bf16(v_broadcast_element_f32(B_vec, (T0)),         \
                                                     v_broadcast_element_f32(B_vec, (T0) + 1), hi_bit_); \
        const bfloat128 Bt_p1_ = bcast_f32_pair_bf16(v_broadcast_element_f32(B_vec, (T1)),         \
                                                     v_broadcast_element_f32(B_vec, (T1) + 1), hi_bit_); \
        const ushort128 trow0_ = (ushort128)(T0) + hi_bit_;                                        \
        const ushort128 trow1_ = (ushort128)(T1) + hi_bit_;                                        \
        const bfloat128 a_p0_ = v_bf16_sel_less_u16_b(u128_, trow0_, (Bt_p0_ * d_p0_) * kk_p0_, (bfloat128)(bf16)0.0f); \
        const bfloat128 a_p1_ = v_bf16_sel_less_u16_b(u128_, trow1_, (Bt_p1_ * d_p1_) * kk_p1_, (bfloat128)(bf16)0.0f); \
        v_bf16_st_tnsr(oc0_, a_out, a_p0_);                                                        \
        v_bf16_st_tnsr(oc1_, a_out, a_p1_);                                                        \
        (A_OUT0) = a_p0_;                                                                          \
        (A_OUT1) = a_p1_;                                                                          \
    } while (0)

void main(tensor kk, tensor qk, tensor cum, tensor bt,
          tensor a_out, tensor x8_out, tensor p_out,
          tensor ws_out, tensor gm_out, tensor tl_out, tensor bt_out, tensor gl_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int BV     = get_dim_size(cum, 1);
    const int BK     = get_dim_size(kk, 2);
    const int REP    = BV / BK;

    {
        const uint64 lanes       = read_lane_id_4b_b();
        const ushort128 lanes128 = read_lane_id_2b_b();
        const ushort128 u128     = lanes128 & (ushort128)63;
        dp_l[0] = lanes;
        dp_l[1] = lanes & 15u;
        dp_u[0] = u128;
        dp_u[1] = lanes128 >> 6;
        dp_u[2] = u128 >> 4;
    }

    for (int k = 0; k < 8; ++k) {
        dp_sh[k]     = (uchar256)(unsigned char)(0x80 + k);
        dp_sh[k + 8] = (uchar256)(unsigned char)(0xa0 + k);
    }

    #pragma loop_unroll(1)
    for (int bv = start[0]; bv < end[0]; ++bv) {
        const int bk = bv / REP;

        int5 v1c = {0, bv, 0, 0, 0};
        const float64 G_vec   = v_f32_ld_tnsr_b(v1c, cum, SW_L0CS);
        const float64 B_vec   = v_f32_ld_tnsr_b(v1c, bt,  SW_L0CS);
        const float64 G_last  = v_broadcast_element_f32(G_vec, 63);
        const float64 gamma_v = exp_vec_f32(G_vec);
        const float64 tail_v  = exp_vec_f32(G_last - G_vec);
        const float64 ws_v    = B_vec * gamma_v;
        const float64 gl_v    = exp_vec_f32(G_last);

        v_bf16_st_tnsr_partial(v1c, ws_out, f32_to_bf16_lo64(ws_v),    63, 0);
        v_bf16_st_tnsr_partial(v1c, gm_out, f32_to_bf16_lo64(gamma_v), 63, 0);
        v_bf16_st_tnsr_partial(v1c, tl_out, f32_to_bf16_lo64(tail_v),  63, 0);
        v_bf16_st_tnsr_partial(v1c, bt_out, f32_to_bf16_lo64(B_vec),   63, 0);
        int5 glc = {0, 0, bv, 0, 0};
        v_f32_st_tnsr(glc, gl_out, gl_v);

        // Phase 1: Stage a01 in VLM + reload constants from VLM -> ZERO VRF spills!
        #pragma loop_unroll(1)
        for (int p = 0; p < 8; ++p) {
            const int r2 = p << 1;
            {
                bfloat128 a0, a1;
                DP_CALC_2PAIRS_BF16(p +  0, r2 +  0, p +  8, r2 + 16, a0, a1);
                dp_a01 = v_bf16_sel_eq_u16_b(dp_u[2], (unsigned short)0, a0, a1);
            }
            {
                bfloat128 a2, a3;
                DP_CALC_2PAIRS_BF16(p + 16, r2 + 32, p + 24, r2 + 48, a2, a3);
                const ushort128 ub = dp_u[2];
                const bfloat128 a23   = v_bf16_sel_eq_u16_b(ub, (unsigned short)2, a2, a3);
                const bfloat128 adiag = v_bf16_sel_less_u16_b(ub, (unsigned short)2, dp_a01, a23);
                const float64_pair_t df = dp_bf16_to_f32_linear(adiag);
                dp_na[r2 + 0] = -df.v1;
                dp_na[r2 + 1] = -df.v2;
            }
        }

        // Phase 2: ONE 4-DG simultaneous 16x16 forward-substitution solving ALL FOUR 16x16 blocks at once!
        const uint64    lane16  = dp_l[1];
        const ushort128 u_blk16 = dp_u[2];
        const bfloat128 v_zero_b = (bfloat128)(bf16)0.0f;
        #pragma loop_unroll(1)
        for (int rq = 0; rq < 4; ++rq) {
            const int r0 = rq << 2;
            const float64 na0 = dp_na[r0 + 0], na1 = dp_na[r0 + 1];
            const float64 na2 = dp_na[r0 + 2], na3 = dp_na[r0 + 3];
            float64 x0 = v_f32_sel_eq_u32_b(lane16, (uint64)(r0 + 0), 1.0f, 0.0f);
            float64 x1 = v_f32_sel_eq_u32_b(lane16, (uint64)(r0 + 1), 1.0f, 0.0f);
            float64 x2 = v_f32_sel_eq_u32_b(lane16, (uint64)(r0 + 2), 1.0f, 0.0f);
            float64 x3 = v_f32_sel_eq_u32_b(lane16, (uint64)(r0 + 3), 1.0f, 0.0f);

            #pragma loop_unroll(1)
            for (int k = 0; k < r0; ++k) {
                const float64  xk  = dp_xv[k];
                const uchar256 shk = dp_sh[k];
                const float64 s0 = v_f32_shuffle_b(na0, shk, 0, na0);
                const float64 s1 = v_f32_shuffle_b(na1, shk, 0, na1);
                const float64 s2 = v_f32_shuffle_b(na2, shk, 0, na2);
                const float64 s3 = v_f32_shuffle_b(na3, shk, 0, na3);
                x0 = v_f32_mac_b(s0, xk, x0);
                x1 = v_f32_mac_b(s1, xk, x1);
                x2 = v_f32_mac_b(s2, xk, x2);
                x3 = v_f32_mac_b(s3, xk, x3);
            }
            const uchar256 shr0 = dp_sh[r0 + 0];
            const uchar256 shr1 = dp_sh[r0 + 1];
            const uchar256 shr2 = dp_sh[r0 + 2];
            const float64 t10 = v_f32_shuffle_b(na1, shr0, 0, na1);
            const float64 t20 = v_f32_shuffle_b(na2, shr0, 0, na2);
            const float64 t30 = v_f32_shuffle_b(na3, shr0, 0, na3);
            x1 = v_f32_mac_b(t10, x0, x1);
            x2 = v_f32_mac_b(t20, x0, x2);
            x3 = v_f32_mac_b(t30, x0, x3);
            const float64 t21 = v_f32_shuffle_b(na2, shr1, 0, na2);
            const float64 t31 = v_f32_shuffle_b(na3, shr1, 0, na3);
            x2 = v_f32_mac_b(t21, x1, x2);
            x3 = v_f32_mac_b(t31, x1, x3);
            x3 = v_f32_mac_b(v_f32_shuffle_b(na3, shr2, 0, na3), x2, x3);

            dp_xv[r0 + 0] = x0; dp_xv[r0 + 1] = x1;
            dp_xv[r0 + 2] = x2; dp_xv[r0 + 3] = x3;

            bfloat128 xb01, xb23;
            DP_F32_PAIR2_TO_BF16(x0, x1, x2, x3, xb01, xb23);
            const int pr0 = rq << 1;
            int5 c0 = {0, pr0 +  0, bv, 0, 0}, c1 = {0, pr0 +  1, bv, 0, 0};
            v_bf16_st_tnsr(c0, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)0, xb01, v_zero_b));
            v_bf16_st_tnsr(c1, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)0, xb23, v_zero_b));
            c0[1] = pr0 +  8; c1[1] = pr0 +  9;
            v_bf16_st_tnsr(c0, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)1, xb01, v_zero_b));
            v_bf16_st_tnsr(c1, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)1, xb23, v_zero_b));
            c0[1] = pr0 + 16; c1[1] = pr0 + 17;
            v_bf16_st_tnsr(c0, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)2, xb01, v_zero_b));
            v_bf16_st_tnsr(c1, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)2, xb23, v_zero_b));
            c0[1] = pr0 + 24; c1[1] = pr0 + 25;
            v_bf16_st_tnsr(c0, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)3, xb01, v_zero_b));
            v_bf16_st_tnsr(c1, x8_out, v_bf16_sel_eq_u16_b(u_blk16, (unsigned short)3, xb23, v_zero_b));
        }
    }
}
