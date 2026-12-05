// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill FUSED MoE Combine (H=2048, J=8) + FP8 Shared Expert Rescale + HC Inject +
// Next-Layer AHC Group RMSNorm (100% ZERO-SPILL VRF b=0..3 + 1-ahead y_flat SWP + 2-float128 DO_ST_SQ!)
// Tensors (dim 0 fastest):
//   0: y_flat     bf16 [H=2048, R_flat]
//   1: slot_row   i32  [64, T]
//   2: rw         f32  [8, T]
//   3: sh_dn      bf16 [H=2048, T]
//   4: sh_gate    bf16 [1, T]
//   5: h          bf16 [8192, T]
//   6: inj_raw    bf16 [4, T]
//   7: next_nw    bf16 [8192]
//   8: h_out      bf16 [8192, T]
//   9: hn_out     bf16 [8192, T]
//  10: row_sc     f32  [64, R_flat]
//  11: sh_act_sc  f32  [64, T]       (FP8 sh_act per-token scale when flags & 2)
//  12: sh_dn_w    bf16 [H=2048]      (natural BF16 per-channel scale of mlp.sh_dn when flags & 2)
// Index space: [24]. Params: valid_t (i32), eps (f32), flags (i32: bit0=fp8_moe, bit1=fp8_shdn).
#include "bf16_sig_lut_gaudi2.h"

#define Q4PF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// 2-way interleaved (lo0,hi0), (lo1,hi1) F32 -> linear BF16 (ZERO VPU stalls!)
#define Q4PF_PAIR2_LINEAR_BF16(LO0, HI0, LO1, HI1, OUT0, OUT1) do {                                \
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

__local__ bfloat128 q4pf_gw[8];      // 2.0 KiB
__local__ bfloat128 q4pf_inj[5];     // 1.25 KiB
__local__ bfloat128 q4pf_tab[2];     // 0.5 KiB  (freed from VRF inside b=0..3!)
__local__ uchar256  q4pf_sh[3];      // 0.75 KiB (freed from VRF inside b=0..3!)
__local__ float128  q4pf_sq[4];      // 2.0 KiB
__local__ bfloat128 q4pf_xv[64];     // 16.0 KiB
__local__ bfloat128 q4pf_nw[64];     // 16.0 KiB (precomputed BF16 1.0 + next_nw)
__local__ bfloat128 q4pf_wsh[16];    // 4.0 KiB  (sh_dn_w -> total 42.5 KiB = 0xaa00 <= 80 KiB VLM!)

void main(tensor y_flat, tensor slot_row, tensor rw, tensor sh_dn, tensor sh_gate,
          tensor h, tensor inj_raw, tensor next_nw,
          tensor h_out, tensor hn_out, tensor row_sc, tensor sh_act_sc, tensor sh_dn_w,
          int valid_t, float eps, int flags)
{
    const int5 start  = get_index_space_offset();
    const int5 end    = start + get_index_space_size();
    const int H       = 2048;
    const int H2      = 4096;
    const int H3      = 6144;
    const int T       = get_dim_size(rw, 1);
    const int vt      = (valid_t > 0 && valid_t < T) ? valid_t : T;
    const int fp8_moe = flags & 1;
    const int fp8_sh  = (flags >> 1) & 1;
    const float inv_gs = 1.0f / 2048.0f;

    {
        bfloat128 t0_i, t1_i;
        bf16_sig_lut_init(&t0_i, &t1_i);
        q4pf_tab[0] = t0_i;
        q4pf_tab[1] = t1_i;
    }

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4pf_sh[0] = *((uchar256*)&c4u);
    q4pf_sh[1] = *((uchar256*)&c2u);
    q4pf_sh[2] = *((uchar256*)&c1u);
    const int grps_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                      SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    // Preload and pre-add 1.0f to next_nw ONCE in F32 -> store as BF16 (16 KiB VLM) + preload sh_dn_w BF16 scales!
    #pragma loop_unroll(1)
    for (int i = 0; i < 64; i += 2) {
        int5 w0 = {i << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        const float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(w0, next_nw));
        const float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(w1, next_nw));
        const float64_pair_t o0 = {f0.v1 + 1.0f, f0.v2 + 1.0f};
        const float64_pair_t o1 = {f1.v1 + 1.0f, f1.v2 + 1.0f};
        q4pf_nw[i]     = v_convert_f32_to_bf16_all_b(o0);
        q4pf_nw[i + 1] = v_convert_f32_to_bf16_all_b(o1);
    }
    if (fp8_sh) {
        for (int i = 0; i < 16; ++i) {
            int5 swc = {i << 7, 0, 0, 0, 0};
            q4pf_wsh[i] = v_bf16_ld_tnsr_b(swc, sh_dn_w);
        }
    }

    int rows_s[8];
    const int per = (vt + 23) / 24;
    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            float ws_s[8];
            for (int j = 0; j < 8; ++j) {
                int5 jc = {j, t, 0, 0, 0};
                int r = s_i32_ld_g((__global__ int*)gen_addr(jc, slot_row));
                float w = s_f32_ld_g((__global__ float*)gen_addr(jc, rw));
                if (r < 0) { r = 0; w = 0.0f; }
                rows_s[j] = r;
                ws_s[j] = w;
            }
            // Compute q4pf_gw[0..7] IMMEDIATELY so rs0..rs7 NEVER stay live across BF16_SIG4_LUT -> ZERO spills!
            if (fp8_moe) {
                int5 rsc0 = {0, rows_s[0], 0, 0, 0}, rsc1 = {0, rows_s[1], 0, 0, 0};
                int5 rsc2 = {0, rows_s[2], 0, 0, 0}, rsc3 = {0, rows_s[3], 0, 0, 0};
                int5 rsc4 = {0, rows_s[4], 0, 0, 0}, rsc5 = {0, rows_s[5], 0, 0, 0};
                int5 rsc6 = {0, rows_s[6], 0, 0, 0}, rsc7 = {0, rows_s[7], 0, 0, 0};
                const float64 w0 = (float64)ws_s[0] * v_f32_ld_tnsr_b(rsc0, row_sc, SW_L0CS);
                const float64 w1 = (float64)ws_s[1] * v_f32_ld_tnsr_b(rsc1, row_sc, SW_L0CS);
                const float64 w2 = (float64)ws_s[2] * v_f32_ld_tnsr_b(rsc2, row_sc, SW_L0CS);
                const float64 w3 = (float64)ws_s[3] * v_f32_ld_tnsr_b(rsc3, row_sc, SW_L0CS);
                const float64 w4 = (float64)ws_s[4] * v_f32_ld_tnsr_b(rsc4, row_sc, SW_L0CS);
                const float64 w5 = (float64)ws_s[5] * v_f32_ld_tnsr_b(rsc5, row_sc, SW_L0CS);
                const float64 w6 = (float64)ws_s[6] * v_f32_ld_tnsr_b(rsc6, row_sc, SW_L0CS);
                const float64 w7 = (float64)ws_s[7] * v_f32_ld_tnsr_b(rsc7, row_sc, SW_L0CS);
                const float64_pair_t p0 = {w0, w0}, p1 = {w1, w1}, p2 = {w2, w2}, p3 = {w3, w3};
                const float64_pair_t p4 = {w4, w4}, p5 = {w5, w5}, p6 = {w6, w6}, p7 = {w7, w7};
                q4pf_gw[0] = v_convert_f32_to_bf16_all_b(p0); q4pf_gw[1] = v_convert_f32_to_bf16_all_b(p1);
                q4pf_gw[2] = v_convert_f32_to_bf16_all_b(p2); q4pf_gw[3] = v_convert_f32_to_bf16_all_b(p3);
                q4pf_gw[4] = v_convert_f32_to_bf16_all_b(p4); q4pf_gw[5] = v_convert_f32_to_bf16_all_b(p5);
                q4pf_gw[6] = v_convert_f32_to_bf16_all_b(p6); q4pf_gw[7] = v_convert_f32_to_bf16_all_b(p7);
            } else {
                for (int j = 0; j < 8; ++j) q4pf_gw[j] = (bfloat128)(bf16)ws_s[j];
            }

            {
                int5 sgc = {0, t, 0, 0, 0};
                const float sh_g = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
                int5 ic = {0, t, 0, 0, 0};
                const float ir0 = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f;
                ic[0] = 1; const float ir1 = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f;
                ic[0] = 2; const float ir2 = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f;
                ic[0] = 3; const float ir3 = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f;
                const bfloat128 tab0 = q4pf_tab[0], tab1 = q4pf_tab[1];
                const bfloat128 b_sh = (bfloat128)(bf16)sh_g;
                const bfloat128 b_i0 = (bfloat128)(bf16)ir0;
                const bfloat128 b_i1 = (bfloat128)(bf16)ir1;
                const bfloat128 b_i2 = (bfloat128)(bf16)ir2;
                const bfloat128 b_i3 = (bfloat128)(bf16)ir3;
                bfloat128 sg_i0, sg_i1, sg_i2, sg_i3;
                BF16_SIG4_LUT(b_i0, b_i1, b_i2, b_i3, tab0, tab1, sg_i0, sg_i1, sg_i2, sg_i3);
                const bfloat128 two_b = (bfloat128)(bf16)2.0f;
                q4pf_inj[1] = sg_i0 * two_b;
                q4pf_inj[2] = sg_i1 * two_b;
                q4pf_inj[3] = sg_i2 * two_b;
                q4pf_inj[4] = sg_i3 * two_b;
                bfloat128 sg_sh, sg_d1;
                BF16_SIG2_LUT(b_sh, b_sh, tab0, tab1, sg_sh, sg_d1);
                (void)sg_d1;
                if (fp8_sh) {
                    int5 sasc = {0, t, 0, 0, 0};
                    const float64 sh_sc_v = v_f32_ld_tnsr_b(sasc, sh_act_sc, SW_L0CS);
                    const float64_pair_t ssp = {sh_sc_v, sh_sc_v};
                    q4pf_inj[0] = sg_sh * v_convert_f32_to_bf16_all_b(ssp);
                } else {
                    q4pf_inj[0] = sg_sh;
                }
            }

            const float128 f128z = {0};
            q4pf_sq[0] = f128z; q4pf_sq[1] = f128z; q4pf_sq[2] = f128z; q4pf_sq[3] = f128z;

            // Stage 1: Zero-spill VRF b=0..3 combine with 1-ahead y_flat SWP + 2-float128 DO_ST_SQ!
            #pragma loop_unroll(1)
            for (int b = 0; b < 4; ++b) {
                const int col = b << 9;
                const int zb  = b << 2;
                float128 q0 = {0}, q1 = {0}, q2 = {0}, q3 = {0};
                int5 y0 = {col, rows_s[0], 0, 0, 0}, y1 = {col + 128, rows_s[0], 0, 0, 0};
                int5 y2 = {col + 256, rows_s[0], 0, 0, 0}, y3 = {col + 384, rows_s[0], 0, 0, 0};
                bfloat128 u0 = v_bf16_ld_tnsr_b(y0, y_flat, SW_L0CS), u1 = v_bf16_ld_tnsr_b(y1, y_flat, SW_L0CS);
                bfloat128 u2 = v_bf16_ld_tnsr_b(y2, y_flat, SW_L0CS), u3 = v_bf16_ld_tnsr_b(y3, y_flat, SW_L0CS);
                #pragma loop_unroll(1)
                for (int j = 0; j < 7; ++j) {
                    const int nr = rows_s[j + 1];
                    y0[1] = nr; y1[1] = nr; y2[1] = nr; y3[1] = nr;
                    const bfloat128 n0 = v_bf16_ld_tnsr_b(y0, y_flat, SW_L0CS), n1 = v_bf16_ld_tnsr_b(y1, y_flat, SW_L0CS);
                    const bfloat128 n2 = v_bf16_ld_tnsr_b(y2, y_flat, SW_L0CS), n3 = v_bf16_ld_tnsr_b(y3, y_flat, SW_L0CS);
                    const bfloat128 gj = q4pf_gw[j];
                    q0 = v_bf16_mac_acc32_b(u0, gj, q0, 0); q1 = v_bf16_mac_acc32_b(u1, gj, q1, 0);
                    q2 = v_bf16_mac_acc32_b(u2, gj, q2, 0); q3 = v_bf16_mac_acc32_b(u3, gj, q3, 0);
                    u0 = n0; u1 = n1; u2 = n2; u3 = n3;
                }
                int5 sc0 = {col, t, 0, 0, 0}, sc1 = {col + 128, t, 0, 0, 0};
                int5 sc2 = {col + 256, t, 0, 0, 0}, sc3 = {col + 384, t, 0, 0, 0};
                bfloat128 sd0 = v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS);
                bfloat128 sd1 = v_bf16_ld_tnsr_b(sc1, sh_dn, SW_L0CS);
                bfloat128 sd2 = v_bf16_ld_tnsr_b(sc2, sh_dn, SW_L0CS);
                bfloat128 sd3 = v_bf16_ld_tnsr_b(sc3, sh_dn, SW_L0CS);
                int5 o0 = {col, t, 0, 0, 0}, o1 = {col + 128, t, 0, 0, 0};
                int5 o2 = {col + 256, t, 0, 0, 0}, o3 = {col + 384, t, 0, 0, 0};
                bfloat128 h0 = v_bf16_ld_tnsr_b(o0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(o1, h, SW_L0CS);
                bfloat128 h2 = v_bf16_ld_tnsr_b(o2, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(o3, h, SW_L0CS);
                const bfloat128 g7 = q4pf_gw[7];
                q0 = v_bf16_mac_acc32_b(u0, g7, q0, 0); q1 = v_bf16_mac_acc32_b(u1, g7, q1, 0);
                q2 = v_bf16_mac_acc32_b(u2, g7, q2, 0); q3 = v_bf16_mac_acc32_b(u3, g7, q3, 0);

                bfloat128 m0, m1, m2, m3;
                if (fp8_moe) {
                    Q4PF_PAIR2_LINEAR_BF16(q0.v1, q1.v1, q0.v2, q1.v2, m0, m1);
                    Q4PF_PAIR2_LINEAR_BF16(q2.v1, q3.v1, q2.v2, q3.v2, m2, m3);
                } else {
                    m0 = v_convert_f32_to_bf16_all_b(q0); m1 = v_convert_f32_to_bf16_all_b(q1);
                    m2 = v_convert_f32_to_bf16_all_b(q2); m3 = v_convert_f32_to_bf16_all_b(q3);
                }
                if (fp8_sh) {
                    sd0 = sd0 * q4pf_wsh[zb + 0]; sd1 = sd1 * q4pf_wsh[zb + 1];
                    sd2 = sd2 * q4pf_wsh[zb + 2]; sd3 = sd3 * q4pf_wsh[zb + 3];
                }
                const bfloat128 sg_b = q4pf_inj[0];
                const bfloat128 z0 = v_bf16_mac_b(sd0, sg_b, m0);
                const bfloat128 z1 = v_bf16_mac_b(sd1, sg_b, m1);
                const bfloat128 z2 = v_bf16_mac_b(sd2, sg_b, m2);
                const bfloat128 z3 = v_bf16_mac_b(sd3, sg_b, m3);

                #define DO_ST_SQ(G, OFF, NEXT_OFF) do { \
                    int5 no0_ = {(NEXT_OFF) + col, t, 0, 0, 0}, no1_ = {(NEXT_OFF) + col + 128, t, 0, 0, 0}; \
                    int5 no2_ = {(NEXT_OFF) + col + 256, t, 0, 0, 0}, no3_ = {(NEXT_OFF) + col + 384, t, 0, 0, 0}; \
                    bfloat128 nh0_, nh1_, nh2_, nh3_; \
                    if ((G) < 3) { \
                        nh0_ = v_bf16_ld_tnsr_b(no0_, h, SW_L0CS); nh1_ = v_bf16_ld_tnsr_b(no1_, h, SW_L0CS); \
                        nh2_ = v_bf16_ld_tnsr_b(no2_, h, SW_L0CS); nh3_ = v_bf16_ld_tnsr_b(no3_, h, SW_L0CS); \
                    } \
                    const bfloat128 inj_ = q4pf_inj[1 + (G)]; \
                    const bfloat128 ho0_ = v_bf16_mac_b(z0, inj_, h0); \
                    const bfloat128 ho1_ = v_bf16_mac_b(z1, inj_, h1); \
                    const bfloat128 ho2_ = v_bf16_mac_b(z2, inj_, h2); \
                    const bfloat128 ho3_ = v_bf16_mac_b(z3, inj_, h3); \
                    int5 co0_ = {(OFF) + col, t, 0, 0, 0}, co1_ = {(OFF) + col + 128, t, 0, 0, 0}; \
                    int5 co2_ = {(OFF) + col + 256, t, 0, 0, 0}, co3_ = {(OFF) + col + 384, t, 0, 0, 0}; \
                    v_bf16_st_tnsr(co0_, h_out, ho0_); v_bf16_st_tnsr(co1_, h_out, ho1_); \
                    v_bf16_st_tnsr(co2_, h_out, ho2_); v_bf16_st_tnsr(co3_, h_out, ho3_); \
                    const int xv_i_ = ((G) << 4) + zb; \
                    q4pf_xv[xv_i_ + 0] = ho0_; q4pf_xv[xv_i_ + 1] = ho1_; \
                    q4pf_xv[xv_i_ + 2] = ho2_; q4pf_xv[xv_i_ + 3] = ho3_; \
                    float128 t0_ = q4pf_sq[(G)], t1_ = {0}; \
                    t0_ = v_bf16_mac_acc32_b(ho0_, ho0_, t0_, 0); \
                    t1_ = v_bf16_mac_acc32_b(ho1_, ho1_, t1_, 0); \
                    t0_ = v_bf16_mac_acc32_b(ho2_, ho2_, t0_, 0); \
                    t1_ = v_bf16_mac_acc32_b(ho3_, ho3_, t1_, 0); \
                    const float128 sr_ = {t0_.v1 + t1_.v1, t0_.v2 + t1_.v2}; \
                    q4pf_sq[(G)] = sr_; \
                    if ((G) < 3) { h0 = nh0_; h1 = nh1_; h2 = nh2_; h3 = nh3_; } \
                } while (0)
                DO_ST_SQ(0, 0,  H);
                DO_ST_SQ(1, H,  H2);
                DO_ST_SQ(2, H2, H3);
                DO_ST_SQ(3, H3, H3);
                #undef DO_ST_SQ
            }

            // Stage 2: Packed 4-group rsqrt
            const uchar256 c4 = q4pf_sh[0], c2 = q4pf_sh[1], c1 = q4pf_sh[2];
            float64 g0 = q4pf_sq[0].v1 + q4pf_sq[0].v2, g1 = q4pf_sq[1].v1 + q4pf_sq[1].v2;
            float64 g2 = q4pf_sq[2].v1 + q4pf_sq[2].v2, g3 = q4pf_sq[3].v1 + q4pf_sq[3].v2;
            g0 += v_f32_mov_dual_group_all_b(g0, 0xffffffff, 1, 0, 3, 2, Q4PF_ALL_DG, g0);
            g1 += v_f32_mov_dual_group_all_b(g1, 0xffffffff, 1, 0, 3, 2, Q4PF_ALL_DG, g1);
            g2 += v_f32_mov_dual_group_all_b(g2, 0xffffffff, 1, 0, 3, 2, Q4PF_ALL_DG, g2);
            g3 += v_f32_mov_dual_group_all_b(g3, 0xffffffff, 1, 0, 3, 2, Q4PF_ALL_DG, g3);
            g0 += v_f32_mov_dual_group_all_b(g0, 0xffffffff, 2, 3, 0, 1, Q4PF_ALL_DG, g0);
            g1 += v_f32_mov_dual_group_all_b(g1, 0xffffffff, 2, 3, 0, 1, Q4PF_ALL_DG, g1);
            g2 += v_f32_mov_dual_group_all_b(g2, 0xffffffff, 2, 3, 0, 1, Q4PF_ALL_DG, g2);
            g3 += v_f32_mov_dual_group_all_b(g3, 0xffffffff, 2, 3, 0, 1, Q4PF_ALL_DG, g3);
            float64 acc = g0;
            acc = v_f32_mov_dual_group_b(g1, 0xffffffff, 0, 1, MkWr(1, 1), acc);
            acc = v_f32_mov_dual_group_b(g2, 0xffffffff, 0, 2, MkWr(1, 1), acc);
            acc = v_f32_mov_dual_group_b(g3, 0xffffffff, 0, 3, MkWr(1, 1), acc);
            acc += v_f32_mov_group_b(acc, 0xffffffff, grps_, acc);
            acc += v_f32_shuffle_b(acc, c4, 0, acc);
            acc += v_f32_shuffle_b(acc, c2, 0, acc);
            acc += v_f32_shuffle_b(acc, c1, 0, acc);
            acc = v_f32_mac_b(acc, (float64)inv_gs, (float64)eps);
            float64 inv_all = as_float64((int64)0x5f3759df - (as_int64(acc) >> 1));
            const float64 ha = 0.5f * acc;
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);
            inv_all = inv_all * (1.5f - ha * inv_all * inv_all);
            const float64 i0 = v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 0, 0, 0, 0, Q4PF_ALL_DG, inv_all);
            const float64 i1 = v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 1, 1, 1, 1, Q4PF_ALL_DG, inv_all);
            const float64 i2 = v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 2, 2, 2, 2, Q4PF_ALL_DG, inv_all);
            const float64 i3 = v_f32_mov_dual_group_all_b(inv_all, 0xffffffff, 3, 3, 3, 3, Q4PF_ALL_DG, inv_all);
            const float64_pair_t ip0 = {i0, i0}, ip1 = {i1, i1}, ip2 = {i2, i2}, ip3 = {i3, i3};
            const bfloat128 inv_b[4] = {
                v_convert_f32_to_bf16_all_b(ip0), v_convert_f32_to_bf16_all_b(ip1),
                v_convert_f32_to_bf16_all_b(ip2), v_convert_f32_to_bf16_all_b(ip3),
            };

            // Stage 3: 4-vector unrolled native-BF16 norm -> hn_out
            #pragma loop_unroll(1)
            for (int g = 0; g < 4; ++g) {
                const bfloat128 invb = inv_b[g];
                const int woff = g << 4;
                const int base = g << 11;
                #pragma loop_unroll(1)
                for (int i = 0; i < 16; i += 4) {
                    const bfloat128 nb0 = (q4pf_xv[woff + i + 0] * invb) * q4pf_nw[woff + i + 0];
                    const bfloat128 nb1 = (q4pf_xv[woff + i + 1] * invb) * q4pf_nw[woff + i + 1];
                    const bfloat128 nb2 = (q4pf_xv[woff + i + 2] * invb) * q4pf_nw[woff + i + 2];
                    const bfloat128 nb3 = (q4pf_xv[woff + i + 3] * invb) * q4pf_nw[woff + i + 3];
                    int5 o0 = {base + ((i + 0) << 7), t, 0, 0, 0};
                    int5 o1 = {base + ((i + 1) << 7), t, 0, 0, 0};
                    int5 o2 = {base + ((i + 2) << 7), t, 0, 0, 0};
                    int5 o3 = {base + ((i + 3) << 7), t, 0, 0, 0};
                    v_bf16_st_tnsr(o0, hn_out, nb0);
                    v_bf16_st_tnsr(o1, hn_out, nb1);
                    v_bf16_st_tnsr(o2, hn_out, nb2);
                    v_bf16_st_tnsr(o3, hn_out, nb3);
                }
            }
        }
    }
}
