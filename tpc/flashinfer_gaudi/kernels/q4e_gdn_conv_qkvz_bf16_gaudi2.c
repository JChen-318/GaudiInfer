// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp ZERO-COPY, B-Batched, ZERO-SPILL GDN prefill conv + 10-op Shuffle-LUT SiLU + 8-row Interleaved Packed-DG L2-Norm!
// Wave-4 ZERO-SPILL + 8-Row Lookahead:
//  - Native BF16 4-tap FMA (v_bf16_mac_b) + tap-by-tap VLM conv_w[4] -> kills 8 float128 VRF regs + 4 cvts + 4 persistent weight regs!
//  - 8-row lookahead (b3..b6 + b7..b10 = 2 KiB/TPC in-flight!) on BOTH V and Q/K paths!
//  - Split PACK_SQ4(u) & PACK_SQ4(v) so only 4 output vectors are ever live at once -> ZERO VRF spills!
// Tensors (dim 0 fastest):
//   qkvz     bf16 [C+Z, B * L_seq]
//   conv_in  bf16 [C, 3 * B]
//   conv_w   bf16 [C, 4]
//   qc       bf16 [128, C_chunk, N_seq * B * HK]
//   kc       bf16 [128, C_chunk, N_seq * B * HK]
//   vc       bf16 [128, C_chunk, N_seq * B * HV]
//   conv_out bf16 [C, 3 * B]
// Index space: [ngroups * B * (2 * HK + HV)]. Params: none.
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 cqv_u[4];
__local__ bfloat128 cqv_w[4];
__local__ uchar256  cqv_shuf[3];

#define CQV_SILU4(V0, V1, V2, V3, X0, X1, X2, X3) do {                                         \
    bfloat128 sg0_, sg1_, sg2_, sg3_;                                                           \
    BF16_SIG4_LUT((X0), (X1), (X2), (X3), tab0, tab1, sg0_, sg1_, sg2_, sg3_);                  \
    (V0) = (X0) * sg0_; (V1) = (X1) * sg1_; (V2) = (X2) * sg2_; (V3) = (X3) * sg3_;             \
} while (0)

// Native BF16 4-tap FMA: tap-by-tap VLM weight reload uses ONLY 1 VRF reg for w and 0 float128 regs!
#define CQV_CONV4_BF16(X0, X1, X2, X3, S0, S1, S2, B3, B4, B5, B6) do {                         \
    const bfloat128 w0_ = cqv_w[0];                                                             \
    bfloat128 a0_ = (S0) * w0_, a1_ = (S1) * w0_, a2_ = (S2) * w0_, a3_ = (B3) * w0_;           \
    const bfloat128 w1_ = cqv_w[1];                                                             \
    a0_ = v_bf16_mac_b((S1), w1_, a0_); a1_ = v_bf16_mac_b((S2), w1_, a1_);                     \
    a2_ = v_bf16_mac_b((B3), w1_, a2_); a3_ = v_bf16_mac_b((B4), w1_, a3_);                     \
    const bfloat128 w2_ = cqv_w[2];                                                             \
    a0_ = v_bf16_mac_b((S2), w2_, a0_); a1_ = v_bf16_mac_b((B3), w2_, a1_);                     \
    a2_ = v_bf16_mac_b((B4), w2_, a2_); a3_ = v_bf16_mac_b((B5), w2_, a3_);                     \
    const bfloat128 w3_ = cqv_w[3];                                                             \
    (X0) = v_bf16_mac_b((B3), w3_, a0_); (X1) = v_bf16_mac_b((B4), w3_, a1_);                   \
    (X2) = v_bf16_mac_b((B5), w3_, a2_); (X3) = v_bf16_mac_b((B6), w3_, a3_);                   \
} while (0)

#define CQV_PACK_SQ4(U0, U1, U2, U3, ACC_OUT) do {                                              \
    const int __all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;  \
    float128 __q0 = {0}, __q1 = {0}, __q2 = {0}, __q3 = {0};                                    \
    __q0 = v_bf16_mac_acc32_b((U0), (U0), __q0, 0); __q1 = v_bf16_mac_acc32_b((U1), (U1), __q1, 0); \
    __q2 = v_bf16_mac_acc32_b((U2), (U2), __q2, 0); __q3 = v_bf16_mac_acc32_b((U3), (U3), __q3, 0); \
    float64 __s0 = __q0.v1 + __q0.v2, __s1 = __q1.v1 + __q1.v2;                                 \
    float64 __s2 = __q2.v1 + __q2.v2, __s3 = __q3.v1 + __q3.v2;                                 \
    __s0 += v_f32_mov_dual_group_all_b(__s0, 0xffffffff, 1, 0, 3, 2, __all, __s0);              \
    __s1 += v_f32_mov_dual_group_all_b(__s1, 0xffffffff, 1, 0, 3, 2, __all, __s1);              \
    __s2 += v_f32_mov_dual_group_all_b(__s2, 0xffffffff, 1, 0, 3, 2, __all, __s2);              \
    __s3 += v_f32_mov_dual_group_all_b(__s3, 0xffffffff, 1, 0, 3, 2, __all, __s3);              \
    __s0 += v_f32_mov_dual_group_all_b(__s0, 0xffffffff, 2, 3, 0, 1, __all, __s0);              \
    __s1 += v_f32_mov_dual_group_all_b(__s1, 0xffffffff, 2, 3, 0, 1, __all, __s1);              \
    __s2 += v_f32_mov_dual_group_all_b(__s2, 0xffffffff, 2, 3, 0, 1, __all, __s2);              \
    __s3 += v_f32_mov_dual_group_all_b(__s3, 0xffffffff, 2, 3, 0, 1, __all, __s3);              \
    float64 __a = __s0;                                                                         \
    __a = v_f32_mov_dual_group_b(__s1, 0xffffffff, 0, 1, MkWr(1, 1), __a);                      \
    __a = v_f32_mov_dual_group_b(__s2, 0xffffffff, 0, 2, MkWr(1, 1), __a);                      \
    (ACC_OUT) = v_f32_mov_dual_group_b(__s3, 0xffffffff, 0, 3, MkWr(1, 1), __a);                \
} while (0)

#define CQV_APPLY_INV4(U0, U1, U2, U3, INV) do {                                                \
    const int __all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;  \
    const float64 __i0 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 0, 0, 0, 0, __all, (INV)); \
    const float64 __i1 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 1, 1, 1, 1, __all, (INV)); \
    const float64 __i2 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 2, 2, 2, 2, __all, (INV)); \
    const float64 __i3 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 3, 3, 3, 3, __all, (INV)); \
    const float64_pair_t __p0 = {__i0, __i0}, __p1 = {__i1, __i1};                              \
    const float64_pair_t __p2 = {__i2, __i2}, __p3 = {__i3, __i3};                              \
    (U0) = (U0) * v_convert_f32_to_bf16_all_b(__p0);                                            \
    (U1) = (U1) * v_convert_f32_to_bf16_all_b(__p1);                                            \
    (U2) = (U2) * v_convert_f32_to_bf16_all_b(__p2);                                            \
    (U3) = (U3) * v_convert_f32_to_bf16_all_b(__p3);                                            \
} while (0)

#define CQV_RSQRT2(AA, AB, IA, IB, SCALE) do {                                                  \
    const int __grps = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |    \
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;                                   \
    const uchar256 __c4 = cqv_shuf[0], __c2 = cqv_shuf[1], __c1 = cqv_shuf[2];                  \
    (AA) += v_f32_mov_group_b((AA), 0xffffffff, __grps, (AA));                                  \
    (AB) += v_f32_mov_group_b((AB), 0xffffffff, __grps, (AB));                                  \
    (AA) += v_f32_shuffle_b((AA), __c4, 0, (AA)); (AB) += v_f32_shuffle_b((AB), __c4, 0, (AB)); \
    (AA) += v_f32_shuffle_b((AA), __c2, 0, (AA)); (AB) += v_f32_shuffle_b((AB), __c2, 0, (AB)); \
    (AA) += v_f32_shuffle_b((AA), __c1, 0, (AA)); (AB) += v_f32_shuffle_b((AB), __c1, 0, (AB)); \
    (AA) += 1.0e-6f; (AB) += 1.0e-6f;                                                           \
    float64 __ia = as_float64((int64)0x5f3759df - (as_int64(AA) >> 1));                         \
    float64 __ib = as_float64((int64)0x5f3759df - (as_int64(AB) >> 1));                         \
    const float64 __ha = 0.5f * (AA), __hb = 0.5f * (AB);                                       \
    __ia = __ia * (1.5f - __ha * __ia * __ia); __ib = __ib * (1.5f - __hb * __ib * __ib);       \
    __ia = __ia * (1.5f - __ha * __ia * __ia); __ib = __ib * (1.5f - __hb * __ib * __ib);       \
    (IA) = __ia * (SCALE); (IB) = __ib * (SCALE);                                               \
} while (0)

#define CQV_RUN_QK(DST_TENSOR, SCALE) do {                                                      \
    _Pragma("loop_unroll(1)")                                                                   \
    for (int lci = ci0; lci < ci1; ++lci) {                                                     \
        const int bh = (lci * B + b) * HK + h;                                                  \
        const int t0 = seq_t0 + lci * C_chunk;                                                  \
        _Pragma("loop_unroll(1)")                                                               \
        for (int r = 0; r < C_chunk; r += 8) {                                                  \
            bfloat128 x0, x1, x2, x3, u0, u1, u2, u3;                                           \
            bfloat128 n0, n1, n2, n3;                                                           \
            {                                                                                   \
                const int nt = t0 + r + 8;                                                      \
                pl0[1] = nt + 0; pl1[1] = nt + 1; pl2[1] = nt + 2; pl3[1] = nt + 3;             \
                n0 = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);                                      \
                n1 = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);                                      \
                n2 = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);                                      \
                n3 = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);                                      \
            }                                                                                   \
            CQV_CONV4_BF16(x0, x1, x2, x3, s0, s1, s2, b3, b4, b5, b6);                         \
            s0 = b4; s1 = b5; s2 = b6;                                                          \
            b3 = n0; b4 = n1; b5 = n2; b6 = n3;                                                 \
            CQV_SILU4(u0, u1, u2, u3, x0, x1, x2, x3);                                          \
            float64 acca;                                                                       \
            CQV_PACK_SQ4(u0, u1, u2, u3, acca);                                                 \
            cqv_u[0] = u0; cqv_u[1] = u1; cqv_u[2] = u2; cqv_u[3] = u3;                         \
                                                                                                \
            bfloat128 y0, y1, y2, y3, v0, v1, v2, v3;                                           \
            {                                                                                   \
                const int nt = t0 + r + 12;                                                     \
                pl0[1] = nt + 0; pl1[1] = nt + 1; pl2[1] = nt + 2; pl3[1] = nt + 3;             \
                n0 = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);                                      \
                n1 = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);                                      \
                n2 = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);                                      \
                n3 = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);                                      \
            }                                                                                   \
            CQV_CONV4_BF16(y0, y1, y2, y3, s0, s1, s2, b7, b8, b9, b10);                        \
            s0 = b8; s1 = b9; s2 = b10;                                                         \
            b7 = n0; b8 = n1; b9 = n2; b10 = n3;                                                \
            CQV_SILU4(v0, v1, v2, v3, y0, y1, y2, y3);                                          \
            float64 accb, ia, ib;                                                               \
            CQV_PACK_SQ4(v0, v1, v2, v3, accb);                                                 \
            CQV_RSQRT2(acca, accb, ia, ib, (SCALE));                                            \
            CQV_APPLY_INV4(v0, v1, v2, v3, ib);                                                 \
            int5 oc4 = {0, r + 4, bh, 0, 0}, oc5 = {0, r + 5, bh, 0, 0};                        \
            int5 oc6 = {0, r + 6, bh, 0, 0}, oc7 = {0, r + 7, bh, 0, 0};                        \
            v_bf16_st_tnsr(oc4, (DST_TENSOR), v0); v_bf16_st_tnsr(oc5, (DST_TENSOR), v1);       \
            v_bf16_st_tnsr(oc6, (DST_TENSOR), v2); v_bf16_st_tnsr(oc7, (DST_TENSOR), v3);       \
            u0 = cqv_u[0]; u1 = cqv_u[1]; u2 = cqv_u[2]; u3 = cqv_u[3];                         \
            CQV_APPLY_INV4(u0, u1, u2, u3, ia);                                                 \
            int5 oc0 = {0, r + 0, bh, 0, 0}, oc1 = {0, r + 1, bh, 0, 0};                        \
            int5 oc2 = {0, r + 2, bh, 0, 0}, oc3 = {0, r + 3, bh, 0, 0};                        \
            v_bf16_st_tnsr(oc0, (DST_TENSOR), u0); v_bf16_st_tnsr(oc1, (DST_TENSOR), u1);       \
            v_bf16_st_tnsr(oc2, (DST_TENSOR), u2); v_bf16_st_tnsr(oc3, (DST_TENSOR), u3);       \
        }                                                                                       \
    }                                                                                           \
} while (0)

void main(tensor qkvz, tensor conv_in, tensor conv_w, tensor qc, tensor kc, tensor vc, tensor conv_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int C_chunk = get_dim_size(qc, 1);
    const int T_tot   = get_dim_size(qkvz, 1);
    const int B       = get_dim_size(conv_in, 1) / 3;
    const int L_seq   = T_tot / B;
    const int N_seq   = L_seq / C_chunk;
    const int N_tot   = N_seq * B;
    const int HK      = get_dim_size(qc, 2) / N_tot;
    const int HV      = get_dim_size(vc, 2) / N_tot;
    const int ntiles  = 2 * HK + HV;
    const int G       = (N_seq >= 16) ? 8 : ((N_seq >= 4) ? 4 : 1);
    const int bt_tot  = B * ntiles;
    const float q_scale = 0.08838834764831845f;

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    cqv_shuf[0] = *((uchar256*)&c4u);
    cqv_shuf[1] = *((uchar256*)&c2u);
    cqv_shuf[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int g_id = idx / bt_tot;
        const int rem  = idx - g_id * bt_tot;
        const int b    = rem / ntiles;
        const int raw_t = rem - b * ntiles;
        const int two_hk = 2 * HK;
        int tile;
        if (two_hk == HV) {
            tile = ((raw_t & 1) == 0) ? (raw_t >> 1) : (two_hk + (raw_t >> 1));
        } else {
            tile = raw_t;
        }
        const int c = tile * 128;

        const int ci0 = g_id * G;
        int ci1 = ci0 + G;
        if (ci1 > N_seq) ci1 = N_seq;
        if (ci0 >= ci1) continue;

        int5 wc0 = {c, 0, 0, 0, 0}, wc1 = {c, 1, 0, 0, 0}, wc2 = {c, 2, 0, 0, 0}, wc3 = {c, 3, 0, 0, 0};
        cqv_w[0] = v_bf16_ld_tnsr_b(wc0, conv_w);
        cqv_w[1] = v_bf16_ld_tnsr_b(wc1, conv_w);
        cqv_w[2] = v_bf16_ld_tnsr_b(wc2, conv_w);
        cqv_w[3] = v_bf16_ld_tnsr_b(wc3, conv_w);

        const int kind = tile < HK ? 0 : (tile < 2 * HK ? 1 : 2);
        const int h = kind == 0 ? tile : (kind == 1 ? tile - HK : tile - 2 * HK);
        const int seq_t0 = b * L_seq;
        const int t_start = seq_t0 + ci0 * C_chunk;

        bfloat128 s0, s1, s2;
        if (ci0 == 0) {
            int5 ic0 = {c, b * 3 + 0, 0, 0, 0}, ic1 = {c, b * 3 + 1, 0, 0, 0}, ic2 = {c, b * 3 + 2, 0, 0, 0};
            s0 = v_bf16_ld_tnsr_b(ic0, conv_in);
            s1 = v_bf16_ld_tnsr_b(ic1, conv_in);
            s2 = v_bf16_ld_tnsr_b(ic2, conv_in);
        } else {
            int5 qc0 = {c, t_start - 3, 0, 0, 0}, qc1 = {c, t_start - 2, 0, 0, 0}, qc2 = {c, t_start - 1, 0, 0, 0};
            s0 = v_bf16_ld_tnsr_b(qc0, qkvz, SW_L0CS);
            s1 = v_bf16_ld_tnsr_b(qc1, qkvz, SW_L0CS);
            s2 = v_bf16_ld_tnsr_b(qc2, qkvz, SW_L0CS);
        }

        // 8-row prologue prefetch (2 KiB/TPC in-flight!)
        int5 pl0 = {c, t_start + 0, 0, 0, 0}, pl1 = {c, t_start + 1, 0, 0, 0};
        int5 pl2 = {c, t_start + 2, 0, 0, 0}, pl3 = {c, t_start + 3, 0, 0, 0};
        bfloat128 b3  = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);
        bfloat128 b4  = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);
        bfloat128 b5  = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);
        bfloat128 b6  = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);
        pl0[1] = t_start + 4; pl1[1] = t_start + 5; pl2[1] = t_start + 6; pl3[1] = t_start + 7;
        bfloat128 b7  = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);
        bfloat128 b8  = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);
        bfloat128 b9  = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);
        bfloat128 b10 = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);

        if (kind == 2) {
            #pragma loop_unroll(1)
            for (int lci = ci0; lci < ci1; ++lci) {
                const int bh = (lci * B + b) * HV + h;
                const int t0 = seq_t0 + lci * C_chunk;
                #pragma loop_unroll(1)
                for (int r = 0; r < C_chunk; r += 8) {
                    bfloat128 x0, x1, x2, x3, v0, v1, v2, v3;
                    bfloat128 n0, n1, n2, n3;
                    {
                        const int nt = t0 + r + 8;
                        pl0[1] = nt + 0; pl1[1] = nt + 1; pl2[1] = nt + 2; pl3[1] = nt + 3;
                        n0 = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);
                        n1 = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);
                        n2 = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);
                        n3 = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);
                    }
                    CQV_CONV4_BF16(x0, x1, x2, x3, s0, s1, s2, b3, b4, b5, b6);
                    s0 = b4; s1 = b5; s2 = b6;
                    b3 = n0; b4 = n1; b5 = n2; b6 = n3;
                    CQV_SILU4(v0, v1, v2, v3, x0, x1, x2, x3);
                    int5 oc0 = {0, r, bh, 0, 0}, oc1 = {0, r + 1, bh, 0, 0};
                    int5 oc2 = {0, r + 2, bh, 0, 0}, oc3 = {0, r + 3, bh, 0, 0};
                    v_bf16_st_tnsr(oc0, vc, v0); v_bf16_st_tnsr(oc1, vc, v1);
                    v_bf16_st_tnsr(oc2, vc, v2); v_bf16_st_tnsr(oc3, vc, v3);

                    bfloat128 y0, y1, y2, y3, u0, u1, u2, u3;
                    {
                        const int nt = t0 + r + 12;
                        pl0[1] = nt + 0; pl1[1] = nt + 1; pl2[1] = nt + 2; pl3[1] = nt + 3;
                        n0 = v_bf16_ld_tnsr_b(pl0, qkvz, SW_L0CS);
                        n1 = v_bf16_ld_tnsr_b(pl1, qkvz, SW_L0CS);
                        n2 = v_bf16_ld_tnsr_b(pl2, qkvz, SW_L0CS);
                        n3 = v_bf16_ld_tnsr_b(pl3, qkvz, SW_L0CS);
                    }
                    CQV_CONV4_BF16(y0, y1, y2, y3, s0, s1, s2, b7, b8, b9, b10);
                    s0 = b8; s1 = b9; s2 = b10;
                    b7 = n0; b8 = n1; b9 = n2; b10 = n3;
                    CQV_SILU4(u0, u1, u2, u3, y0, y1, y2, y3);
                    oc0[1] = r + 4; oc1[1] = r + 5; oc2[1] = r + 6; oc3[1] = r + 7;
                    v_bf16_st_tnsr(oc0, vc, u0); v_bf16_st_tnsr(oc1, vc, u1);
                    v_bf16_st_tnsr(oc2, vc, u2); v_bf16_st_tnsr(oc3, vc, u3);
                }
            }
        } else if (kind == 0) {
            CQV_RUN_QK(qc, q_scale);
        } else {
            CQV_RUN_QK(kc, 1.0f);
        }

        if (ci1 == N_seq) {
            int5 cc0 = {c, b * 3 + 0, 0, 0, 0}, cc1 = {c, b * 3 + 1, 0, 0, 0}, cc2 = {c, b * 3 + 2, 0, 0, 0};
            v_bf16_st_tnsr(cc0, conv_out, s0);
            v_bf16_st_tnsr(cc1, conv_out, s1);
            v_bf16_st_tnsr(cc2, conv_out, s2);
        }
    }
}
