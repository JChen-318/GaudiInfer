// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe ULTRA-FAST Fused GDN Prefill Decay + Mask + Exact 16x16 Diagonal Inverse X_16 = (I + A_16)^{-1}
// + Compact Off-Diagonal Blocks (A_10, A_32, A_bot) for Zero-64x64-Doubling Block-Recursive Solve!
// Eliminates ALL 6 full [BV, 64, 64] doubling GEMMs + 3 mul + 3 sub + 44 MiB/L sparse writes (~15.6 GiB HBM saved!).
// Uses Gaudi2 1-cycle 16-lane Dual-Group v_f32_shuffle_b (0x80..0x87, 0xa0..0xa7) + 4-row blocked zero-spill F32 forward-sub.
//
// Inputs (TPC dim 0 fastest):
//   kk       bf16 [128, 32, BK]
//   qk       bf16 [128, 32, BK]
//   cum      f32  [64, BV]
//   bt       f32  [64, BV]
// Outputs (9 tensors; total 13 <= 16):
//   x16_out  bf16 [128, 2, BV, 4]   (Synapse {4, BV, 16, 16} -> zero-copy split along axis 0 into X_00, X_11, X_22, X_33!)
//   aoff_out bf16 [128, 2, BV, 2]   (Synapse {2, BV, 16, 16} -> zero-copy split along axis 0 into A_10, A_32!)
//   abot_out bf16 [128, 8, BV]      (Synapse {BV, 32, 32}    = A[32:64, 0:32]!)
//   p_out    bf16 [128, 32, BV]     (Synapse {BV, 64, 64}    = p_intra!)
//   ws_out   bf16 [64, BV]
//   gm_out   bf16 [64, BV]
//   tl_out   bf16 [64, BV]
//   bt_out   bf16 [64, BV]
//   gl_out   f32  [1, 1, BV]
// Index space: [BV]. Params: none.

__local__ float64  x16_af[16];  // 4 KiB VLM: 16 rows of exact BF16-rounded A[t0..t0+15, 0..63]
__local__ float64  x16_xv[16];  // 4 KiB VLM: 16 solved rows of X_16 = (I + A_16)^{-1}
__local__ float64  x16_pk[4];   // 1 KiB VLM: 4 packed 4x16 float64 blocks -> 2 bfloat128 stores
__local__ uchar256 x16_sh[16];  // 4 KiB VLM: 16 Dual-Group shuffle masks (0x80..0x87, 0xa0..0xa7) -> total 13 KiB VLM!

#define DP16_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline float64 dp16_exp_vec_f32(float64 x) {
    const float64 xc = v_f32_max_b(x, -87.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = (n + 127) << 23;
    const float64 r = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, -87.0f, 0.0f, r);
}

static inline bfloat128 dp16_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

// 2-way interleaved (lo0,hi0),(lo1,hi1) F32 -> linear BF16 (ZERO 4-cycle RAW stalls!)
#define DP16_F32_PAIR2_TO_BF16(LO0, HI0, LO1, HI1, OUT0, OUT1) do {                                \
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

static inline bfloat128 dp16_bcast_f32_pair_bf16(float64 b0, float64 b1, ushort128 hi_bit) {
    float64_pair_t p0 = {b0, b0}, p1 = {b1, b1};
    return v_bf16_sel_eq_u16_b(hi_bit, (unsigned short)0,
                               v_convert_f32_to_bf16_all_b(p0),
                               v_convert_f32_to_bf16_all_b(p1));
}

// 2-way interleaved natural-order BF16 -> F32 linear unpack (ZERO stall bubbles!)
#define DP16_UNPACK2_LINEAR(IN0, IN1, O0, O1, O2, O3) do {                                         \
        const int _u0 = ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10); \
        const int _u1 = ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10); \
        bfloat128 _a1 = v_bf16_unpack_b((IN0), _u0, (bfloat128)0);                                 \
        bfloat128 _a2 = v_bf16_unpack_b((IN0), _u1, (bfloat128)0);                                 \
        bfloat128 _b1 = v_bf16_unpack_b((IN1), _u0, (bfloat128)0);                                 \
        bfloat128 _b2 = v_bf16_unpack_b((IN1), _u1, (bfloat128)0);                                 \
        const bfloat128 _fa = _a1, _fb = _b1;                                                      \
        _a1 = v_bf16_mov_dual_group_b(_a2, 0xffffffff, 0, 1, MkWr(1, 1), _a1);                     \
        _b1 = v_bf16_mov_dual_group_b(_b2, 0xffffffff, 0, 1, MkWr(1, 1), _b1);                     \
        _a1 = v_bf16_mov_dual_group_b(_fa, 0xffffffff, 1, 2, MkWr(1, 1), _a1);                     \
        _b1 = v_bf16_mov_dual_group_b(_fb, 0xffffffff, 1, 2, MkWr(1, 1), _b1);                     \
        _a1 = v_bf16_mov_dual_group_b(_a2, 0xffffffff, 1, 3, MkWr(1, 1), _a1);                     \
        _b1 = v_bf16_mov_dual_group_b(_b2, 0xffffffff, 1, 3, MkWr(1, 1), _b1);                     \
        _a2 = v_bf16_mov_dual_group_b(_fa, 0xffffffff, 2, 0, MkWr(1, 1), _a2);                     \
        _b2 = v_bf16_mov_dual_group_b(_fb, 0xffffffff, 2, 0, MkWr(1, 1), _b2);                     \
        _a2 = v_bf16_mov_dual_group_b(_a2, 0xffffffff, 2, 1, MkWr(1, 1), _a2);                     \
        _b2 = v_bf16_mov_dual_group_b(_b2, 0xffffffff, 2, 1, MkWr(1, 1), _b2);                     \
        _a2 = v_bf16_mov_dual_group_b(_fa, 0xffffffff, 3, 2, MkWr(1, 1), _a2);                     \
        _b2 = v_bf16_mov_dual_group_b(_fb, 0xffffffff, 3, 2, MkWr(1, 1), _b2);                     \
        (O0) = v_convert_bf16_to_f32_all_b(_a1).v1; (O1) = v_convert_bf16_to_f32_all_b(_a2).v1;    \
        (O2) = v_convert_bf16_to_f32_all_b(_b1).v1; (O3) = v_convert_bf16_to_f32_all_b(_b2).v1;    \
    } while (0)

#define DP16_PACK4_DG(R0, R1, R2, R3, SRC_DG, OUT) do {                                            \
        float64 _o = v_f32_mov_dual_group_all_b((R0), 0xffffffff, (SRC_DG), (SRC_DG), (SRC_DG), (SRC_DG), DP16_ALL_DG, (R0)); \
        _o = v_f32_mov_dual_group_b((R1), 0xffffffff, (SRC_DG), 1, MkWr(1, 1), _o);                \
        _o = v_f32_mov_dual_group_b((R2), 0xffffffff, (SRC_DG), 2, MkWr(1, 1), _o);                \
        (OUT) = v_f32_mov_dual_group_b((R3), 0xffffffff, (SRC_DG), 3, MkWr(1, 1), _o);             \
    } while (0)

#define DP16_CALC_4ROWS(T_BASE, AF_OFF) do {                                                       \
        const int pr0_ = (T_BASE) >> 1;                                                            \
        const int pr1_ = pr0_ + 1;                                                                 \
        int5 kc0_ = {0, pr0_, bk, 0, 0}, kc1_ = {0, pr1_, bk, 0, 0};                               \
        const bfloat128 kk_p0_ = v_bf16_ld_tnsr_b(kc0_, kk, SW_L0CS);                              \
        const bfloat128 qk_p0_ = v_bf16_ld_tnsr_b(kc0_, qk, SW_L0CS);                              \
        const bfloat128 kk_p1_ = v_bf16_ld_tnsr_b(kc1_, kk, SW_L0CS);                              \
        const bfloat128 qk_p1_ = v_bf16_ld_tnsr_b(kc1_, qk, SW_L0CS);                              \
        const float64 Gt0_ = v_broadcast_element_f32(G_vec, (T_BASE));                             \
        const float64 Gt1_ = v_broadcast_element_f32(G_vec, (T_BASE) + 1);                         \
        const float64 Gt2_ = v_broadcast_element_f32(G_vec, (T_BASE) + 2);                         \
        const float64 Gt3_ = v_broadcast_element_f32(G_vec, (T_BASE) + 3);                         \
        const float64 arg0_ = v_f32_sel_leq_u32_b(lanes, (uint64)(T_BASE),       Gt0_ - G_vec, -87.0f); \
        const float64 arg1_ = v_f32_sel_leq_u32_b(lanes, (uint64)((T_BASE) + 1), Gt1_ - G_vec, -87.0f); \
        const float64 arg2_ = v_f32_sel_leq_u32_b(lanes, (uint64)((T_BASE) + 2), Gt2_ - G_vec, -87.0f); \
        const float64 arg3_ = v_f32_sel_leq_u32_b(lanes, (uint64)((T_BASE) + 3), Gt3_ - G_vec, -87.0f); \
        const float64 xc0_ = v_f32_max_b(arg0_, -87.0f), xc1_ = v_f32_max_b(arg1_, -87.0f);        \
        const float64 xc2_ = v_f32_max_b(arg2_, -87.0f), xc3_ = v_f32_max_b(arg3_, -87.0f);        \
        const float64 et0_ = v_f32_mac_b(xc0_, 1.4426950408889634f, (float64)127.0f);              \
        const float64 et1_ = v_f32_mac_b(xc1_, 1.4426950408889634f, (float64)127.0f);              \
        const float64 et2_ = v_f32_mac_b(xc2_, 1.4426950408889634f, (float64)127.0f);              \
        const float64 et3_ = v_f32_mac_b(xc3_, 1.4426950408889634f, (float64)127.0f);              \
        const int64 en0_ = v_convert_f32_to_i32_b(et0_, SW_RHNE);                                  \
        const int64 en1_ = v_convert_f32_to_i32_b(et1_, SW_RHNE);                                  \
        const int64 en2_ = v_convert_f32_to_i32_b(et2_, SW_RHNE);                                  \
        const int64 en3_ = v_convert_f32_to_i32_b(et3_, SW_RHNE);                                  \
        const float64 ef0_ = et0_ - v_convert_i32_to_f32_b(en0_, 0);                               \
        const float64 ef1_ = et1_ - v_convert_i32_to_f32_b(en1_, 0);                               \
        const float64 ef2_ = et2_ - v_convert_i32_to_f32_b(en2_, 0);                               \
        const float64 ef3_ = et3_ - v_convert_i32_to_f32_b(en3_, 0);                               \
        float64 ep0_ = v_f32_mac_b((float64)0.2402265070f, ef0_, (float64)0.6931471806f);          \
        float64 ep1_ = v_f32_mac_b((float64)0.2402265070f, ef1_, (float64)0.6931471806f);          \
        float64 ep2_ = v_f32_mac_b((float64)0.2402265070f, ef2_, (float64)0.6931471806f);          \
        float64 ep3_ = v_f32_mac_b((float64)0.2402265070f, ef3_, (float64)0.6931471806f);          \
        ep0_ = v_f32_mac_b(ep0_, ef0_, (float64)1.0f); ep1_ = v_f32_mac_b(ep1_, ef1_, (float64)1.0f); \
        ep2_ = v_f32_mac_b(ep2_, ef2_, (float64)1.0f); ep3_ = v_f32_mac_b(ep3_, ef3_, (float64)1.0f); \
        const int64 eb0_ = en0_ << 23, eb1_ = en1_ << 23, eb2_ = en2_ << 23, eb3_ = en3_ << 23;    \
        const float64 d0_ = v_f32_sel_leq_f32_b(arg0_, -87.0f, v_zero_f, ep0_ * (*((float64*)&eb0_))); \
        const float64 d1_ = v_f32_sel_leq_f32_b(arg1_, -87.0f, v_zero_f, ep1_ * (*((float64*)&eb1_))); \
        const float64 d2_ = v_f32_sel_leq_f32_b(arg2_, -87.0f, v_zero_f, ep2_ * (*((float64*)&eb2_))); \
        const float64 d3_ = v_f32_sel_leq_f32_b(arg3_, -87.0f, v_zero_f, ep3_ * (*((float64*)&eb3_))); \
        bfloat128 d_p0_, d_p1_;                                                                    \
        DP16_F32_PAIR2_TO_BF16(d0_, d1_, d2_, d3_, d_p0_, d_p1_);                                  \
        const bfloat128 Bt_p0_ = dp16_bcast_f32_pair_bf16(v_broadcast_element_f32(B_vec, (T_BASE)),     \
                                                          v_broadcast_element_f32(B_vec, (T_BASE) + 1), hi_bit); \
        const bfloat128 Bt_p1_ = dp16_bcast_f32_pair_bf16(v_broadcast_element_f32(B_vec, (T_BASE) + 2), \
                                                          v_broadcast_element_f32(B_vec, (T_BASE) + 3), hi_bit); \
        const ushort128 trow0_ = (ushort128)(T_BASE) + hi_bit;                                     \
        const ushort128 trow1_ = (ushort128)((T_BASE) + 2) + hi_bit;                               \
        const bfloat128 a_p0_ = v_bf16_sel_less_u16_b(u128, trow0_, (Bt_p0_ * d_p0_) * kk_p0_, v_zero_b); \
        const bfloat128 a_p1_ = v_bf16_sel_less_u16_b(u128, trow1_, (Bt_p1_ * d_p1_) * kk_p1_, v_zero_b); \
        int5 oc0_ = {0, pr0_, bv, 0, 0}, oc1_ = {0, pr1_, bv, 0, 0};                               \
        v_bf16_st_tnsr(oc0_, p_out, d_p0_ * qk_p0_);                                               \
        v_bf16_st_tnsr(oc1_, p_out, d_p1_ * qk_p1_);                                               \
        float64 a0_, a1_, a2_, a3_;                                                                \
        DP16_UNPACK2_LINEAR(a_p0_, a_p1_, a0_, a1_, a2_, a3_);                                     \
        x16_af[(AF_OFF) + 0] = a0_; x16_af[(AF_OFF) + 1] = a1_;                                    \
        x16_af[(AF_OFF) + 2] = a2_; x16_af[(AF_OFF) + 3] = a3_;                                    \
    } while (0)

void main(tensor kk, tensor qk, tensor cum, tensor bt,
          tensor x16_out, tensor aoff_out, tensor abot_out, tensor p_out,
          tensor ws_out, tensor gm_out, tensor tl_out, tensor bt_out, tensor gl_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int BV     = get_dim_size(cum, 1);
    const int BK     = get_dim_size(kk, 2);
    const int REP    = BV / BK;

    const uint64 lanes       = read_lane_id_4b_b();
    const ushort128 lanes128 = read_lane_id_2b_b();
    const ushort128 u128     = lanes128 & (ushort128)63;
    const ushort128 hi_bit   = lanes128 >> 6;
    const bfloat128 v_zero_b = (bfloat128)(bf16)0.0f;
    const float64   v_zero_f = 0.0f;

    // Precompute 16 Dual-Group shuffle masks in VLM (0x80..0x87 = Group 0, 0xa0..0xa7 = Group 1)
    for (int k = 0; k < 8; ++k) {
        x16_sh[k]     = (uchar256)(unsigned char)(0x80 + k);
        x16_sh[k + 8] = (uchar256)(unsigned char)(0xa0 + k);
    }

    #pragma loop_unroll(1)
    for (int bv = start[0]; bv < end[0]; ++bv) {
        const int bk = bv / REP;

        int5 v1c = {0, bv, 0, 0, 0};
        const float64 G_vec   = v_f32_ld_tnsr_b(v1c, cum, SW_L0CS);
        const float64 B_vec   = v_f32_ld_tnsr_b(v1c, bt,  SW_L0CS);
        const float64 G_last  = v_broadcast_element_f32(G_vec, 63);
        const float64 gamma_v = dp16_exp_vec_f32(G_vec);
        const float64 tail_v  = dp16_exp_vec_f32(G_last - G_vec);
        const float64 ws_v    = B_vec * gamma_v;
        const float64 gl_v    = dp16_exp_vec_f32(G_last);

        v_bf16_st_tnsr_partial(v1c, ws_out, dp16_f32_to_bf16_lo64(ws_v),    63, 0);
        v_bf16_st_tnsr_partial(v1c, gm_out, dp16_f32_to_bf16_lo64(gamma_v), 63, 0);
        v_bf16_st_tnsr_partial(v1c, tl_out, dp16_f32_to_bf16_lo64(tail_v),  63, 0);
        v_bf16_st_tnsr_partial(v1c, bt_out, dp16_f32_to_bf16_lo64(B_vec),   63, 0);
        int5 glc = {0, 0, bv, 0, 0};
        v_f32_st_tnsr(glc, gl_out, gl_v);

        #pragma loop_unroll(1)
        for (int blk = 0; blk < 4; ++blk) {
            const int t0 = blk << 4;
            DP16_CALC_4ROWS(t0 +  0,  0);
            DP16_CALC_4ROWS(t0 +  4,  4);
            DP16_CALC_4ROWS(t0 +  8,  8);
            DP16_CALC_4ROWS(t0 + 12, 12);

            // Emit compact A_10 (blk==1) or A_32 (blk==3) -> aoff_out [128, 2, BV, 2]
            if (blk == 1) {
                float64 q0, q1, q2, q3;
                DP16_PACK4_DG(x16_af[0],  x16_af[1],  x16_af[2],  x16_af[3],  0, q0);
                DP16_PACK4_DG(x16_af[4],  x16_af[5],  x16_af[6],  x16_af[7],  0, q1);
                DP16_PACK4_DG(x16_af[8],  x16_af[9],  x16_af[10], x16_af[11], 0, q2);
                DP16_PACK4_DG(x16_af[12], x16_af[13], x16_af[14], x16_af[15], 0, q3);
                bfloat128 o0, o1;
                DP16_F32_PAIR2_TO_BF16(q0, q1, q2, q3, o0, o1);
                int5 c0 = {0, 0, bv, 0, 0}, c1 = {0, 1, bv, 0, 0};
                v_bf16_st_tnsr(c0, aoff_out, o0);
                v_bf16_st_tnsr(c1, aoff_out, o1);
            } else if (blk == 3) {
                float64 q0, q1, q2, q3;
                DP16_PACK4_DG(x16_af[0],  x16_af[1],  x16_af[2],  x16_af[3],  2, q0);
                DP16_PACK4_DG(x16_af[4],  x16_af[5],  x16_af[6],  x16_af[7],  2, q1);
                DP16_PACK4_DG(x16_af[8],  x16_af[9],  x16_af[10], x16_af[11], 2, q2);
                DP16_PACK4_DG(x16_af[12], x16_af[13], x16_af[14], x16_af[15], 2, q3);
                bfloat128 o0, o1;
                DP16_F32_PAIR2_TO_BF16(q0, q1, q2, q3, o0, o1);
                int5 c0 = {0, 0, bv, 1, 0}, c1 = {0, 1, bv, 1, 0};
                v_bf16_st_tnsr(c0, aoff_out, o0);
                v_bf16_st_tnsr(c1, aoff_out, o1);
            }

            // Emit compact A_bot = A[32:64, 0:32] (blk==2, 3) -> abot_out [128, 8, BV]
            if (blk >= 2) {
                const int bbase = (blk - 2) << 2;
                #pragma loop_unroll(1)
                for (int r = 0; r < 16; r += 8) {
                    float64 p0 = x16_af[r + 0];
                    p0 = v_f32_mov_dual_group_b(x16_af[r + 1], 0xffffffff, 0, 2, MkWr(1, 1), p0);
                    p0 = v_f32_mov_dual_group_b(x16_af[r + 1], 0xffffffff, 1, 3, MkWr(1, 1), p0);
                    float64 p1 = x16_af[r + 2];
                    p1 = v_f32_mov_dual_group_b(x16_af[r + 3], 0xffffffff, 0, 2, MkWr(1, 1), p1);
                    p1 = v_f32_mov_dual_group_b(x16_af[r + 3], 0xffffffff, 1, 3, MkWr(1, 1), p1);
                    float64 p2 = x16_af[r + 4];
                    p2 = v_f32_mov_dual_group_b(x16_af[r + 5], 0xffffffff, 0, 2, MkWr(1, 1), p2);
                    p2 = v_f32_mov_dual_group_b(x16_af[r + 5], 0xffffffff, 1, 3, MkWr(1, 1), p2);
                    float64 p3 = x16_af[r + 6];
                    p3 = v_f32_mov_dual_group_b(x16_af[r + 7], 0xffffffff, 0, 2, MkWr(1, 1), p3);
                    p3 = v_f32_mov_dual_group_b(x16_af[r + 7], 0xffffffff, 1, 3, MkWr(1, 1), p3);
                    bfloat128 o0, o1;
                    DP16_F32_PAIR2_TO_BF16(p0, p1, p2, p3, o0, o1);
                    int5 c0 = {0, bbase + (r >> 2),     bv, 0, 0};
                    int5 c1 = {0, bbase + (r >> 2) + 1, bv, 0, 0};
                    v_bf16_st_tnsr(c0, abot_out, o0);
                    v_bf16_st_tnsr(c1, abot_out, o1);
                }
            }

            // Exact 16x16 F32 forward substitution X_16 = (I + A_16)^{-1} (4-row blocked, ZERO VRF spills!)
            #pragma loop_unroll(1)
            for (int rq = 0; rq < 4; ++rq) {
                const int r0 = rq << 2;
                const float64 na0 = -x16_af[r0 + 0], na1 = -x16_af[r0 + 1];
                const float64 na2 = -x16_af[r0 + 2], na3 = -x16_af[r0 + 3];
                float64 x0 = v_f32_sel_eq_u32_b(lanes, (uint64)(t0 + r0 + 0), 1.0f, 0.0f);
                float64 x1 = v_f32_sel_eq_u32_b(lanes, (uint64)(t0 + r0 + 1), 1.0f, 0.0f);
                float64 x2 = v_f32_sel_eq_u32_b(lanes, (uint64)(t0 + r0 + 2), 1.0f, 0.0f);
                float64 x3 = v_f32_sel_eq_u32_b(lanes, (uint64)(t0 + r0 + 3), 1.0f, 0.0f);

                #pragma loop_unroll(1)
                for (int k = 0; k < r0; ++k) {
                    const float64  xk  = x16_xv[k];
                    const uchar256 shk = x16_sh[k];
                    const float64 s0 = v_f32_shuffle_b(na0, shk, 0, na0);
                    const float64 s1 = v_f32_shuffle_b(na1, shk, 0, na1);
                    const float64 s2 = v_f32_shuffle_b(na2, shk, 0, na2);
                    const float64 s3 = v_f32_shuffle_b(na3, shk, 0, na3);
                    x0 = v_f32_mac_b(s0, xk, x0);
                    x1 = v_f32_mac_b(s1, xk, x1);
                    x2 = v_f32_mac_b(s2, xk, x2);
                    x3 = v_f32_mac_b(s3, xk, x3);
                }
                const uchar256 shr0 = x16_sh[r0 + 0];
                const uchar256 shr1 = x16_sh[r0 + 1];
                const uchar256 shr2 = x16_sh[r0 + 2];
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

                x16_xv[r0 + 0] = x0; x16_xv[r0 + 1] = x1;
                x16_xv[r0 + 2] = x2; x16_xv[r0 + 3] = x3;

                float64 pk;
                if (blk == 0)      { DP16_PACK4_DG(x0, x1, x2, x3, 0, pk); }
                else if (blk == 1) { DP16_PACK4_DG(x0, x1, x2, x3, 1, pk); }
                else if (blk == 2) { DP16_PACK4_DG(x0, x1, x2, x3, 2, pk); }
                else               { DP16_PACK4_DG(x0, x1, x2, x3, 3, pk); }
                x16_pk[rq] = pk;
            }
            bfloat128 xo0, xo1;
            DP16_F32_PAIR2_TO_BF16(x16_pk[0], x16_pk[1], x16_pk[2], x16_pk[3], xo0, xo1);
            int5 xc0 = {0, 0, bv, blk, 0}, xc1 = {0, 1, bv, blk, 0};
            v_bf16_st_tnsr(xc0, x16_out, xo0);
            v_bf16_st_tnsr(xc1, x16_out, xo1);
        }
    }
}
