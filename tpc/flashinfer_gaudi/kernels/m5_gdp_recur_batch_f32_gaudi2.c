// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Multi-Slot Batched GDP (Householder-3, 24 heads) Recurrence.
// Splits (b, h) in [0..B-1] x [0..23] evenly across all 24 TPC cores (exact B items/TPC!).
// Supports heterogeneous per-slot state_side & optional T=4 speculative state snapshots!
// Tensors (dim 0 fastest):
//   ssm_pool  f32  [128, 64, 24, 2, max_slots]  (layer gi's SSM states across all slots & both sides)
//   qkv       bf16 [16896, T_pad]
//   db        bf16 [96, T_pad]
//   a_log     f32  [24]
//   dt_bias   f32  [24]
//   slot_meta i32  [4, B]                       ([0]=slot_id, [1]=in_side, [2]=out_side, [3]=valid_k)
//   ssm_snap  f32  [128, 64, 24, 4, B]          (written when save_snaps != 0)
//   y_out     f32  [64, 24, T_pad]
// Scalar params: SRF 0 = B (int), SRF 1 = K_slot (int: 1 or 4), SRF 2 = save_snaps (int: 0 or 1).
// Index space: [24 * B].
#include "m5_math_gaudi2.h"

volatile __local__ float64 gdpb_s_lo[64];
volatile __local__ float64 gdpb_s_hi[64];

void main(tensor ssm_pool, tensor qkv, tensor db, tensor a_log, tensor dt_bias,
          tensor slot_meta, tensor ssm_snap, tensor y_out,
          int B, int K_slot, int save_snaps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;
    const int64 ilanes  = (int64)read_lane_id_4b_b();
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    (void)B;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int b = wi / 24;
        const int h = wi - b * 24;

        int5 mc = {0, b, 0, 0, 0};
        const int sid  = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta)); mc[0] = 1;
        const int in_s = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta)); mc[0] = 2;
        const int ou_s = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta));
        if (sid < 0) continue;

        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb   = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));

        if (K_slot > 1) {
            #pragma loop_unroll(1)
            for (int r = 0; r < 64; r += 2) {
                int5 sc0 = {0,  r,     h, in_s, sid};
                int5 sc1 = {64, r,     h, in_s, sid};
                int5 sc2 = {0,  r + 1, h, in_s, sid};
                int5 sc3 = {64, r + 1, h, in_s, sid};
                gdpb_s_lo[r]     = v_f32_ld_tnsr_b(sc0, ssm_pool, SW_L0CS);
                gdpb_s_hi[r]     = v_f32_ld_tnsr_b(sc1, ssm_pool, SW_L0CS);
                gdpb_s_lo[r + 1] = v_f32_ld_tnsr_b(sc2, ssm_pool, SW_L0CS);
                gdpb_s_hi[r + 1] = v_f32_ld_tnsr_b(sc3, ssm_pool, SW_L0CS);
            }
        }

        const int t_base = b * K_slot;
        #pragma loop_unroll(1)
        for (int t = 0; t < K_slot; ++t) {
            const int tg = t_base + t;
            int5 dc = {h, tg, 0, 0, 0};
            const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
            const float dec   = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
            dc[0] = 24 + h * 3 + 0; const float b0 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
            dc[0] = 24 + h * 3 + 1; const float b1 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
            dc[0] = 24 + h * 3 + 2; const float b2 = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));

            int5 qc  = {h * 128,              tg, 0, 0, 0};
            int5 k0c = {3072 + h * 384,       tg, 0, 0, 0};
            int5 k1c = {3072 + h * 384 + 128, tg, 0, 0, 0};
            int5 k2c = {3072 + h * 384 + 256, tg, 0, 0, 0};
            const float64_pair_t qf  = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(qc,  qkv, SW_L0CS));
            const float64_pair_t k0f = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(k0c, qkv, SW_L0CS));
            const float64_pair_t k1f = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(k1c, qkv, SW_L0CS));
            const float64_pair_t k2f = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(k2c, qkv, SW_L0CS));

            float64 sq  = v_f32_mac_b(qf.v1,  qf.v1,  qf.v2  * qf.v2);
            float64 sk0 = v_f32_mac_b(k0f.v1, k0f.v1, k0f.v2 * k0f.v2);
            float64 sk1 = v_f32_mac_b(k1f.v1, k1f.v1, k1f.v2 * k1f.v2);
            float64 sk2 = v_f32_mac_b(k2f.v1, k2f.v1, k2f.v2 * k2f.v2);
            M5_SUM64_X4(sq, sk0, sk1, sk2, c4, c2, c1);
            sq += 1.0e-6f; sk0 += 1.0e-6f; sk1 += 1.0e-6f; sk2 += 1.0e-6f;

            float64 nq  = as_float64((int64)0x5f3759df - (as_int64(sq)  >> 1));
            float64 nk0 = as_float64((int64)0x5f3759df - (as_int64(sk0) >> 1));
            float64 nk1 = as_float64((int64)0x5f3759df - (as_int64(sk1) >> 1));
            float64 nk2 = as_float64((int64)0x5f3759df - (as_int64(sk2) >> 1));
            const float64 hq = sq * 0.5f, h0 = sk0 * 0.5f, h1 = sk1 * 0.5f, h2 = sk2 * 0.5f;
            for (int it = 0; it < 3; ++it) {
                nq  = nq  * (1.5f - hq * (nq  * nq));
                nk0 = nk0 * (1.5f - h0 * (nk0 * nk0));
                nk1 = nk1 * (1.5f - h1 * (nk1 * nk1));
                nk2 = nk2 * (1.5f - h2 * (nk2 * nk2));
            }
            nq = nq * q_scale;
            const float64 q_lo  = qf.v1  * nq,  q_hi  = qf.v2  * nq;
            const float64 k0_lo = k0f.v1 * nk0, k0_hi = k0f.v2 * nk0;
            const float64 k1_lo = k1f.v1 * nk1, k1_hi = k1f.v2 * nk1;
            const float64 k2_lo = k2f.v1 * nk2, k2_hi = k2f.v2 * nk2;

            int5 vc0 = {12288 + h * 192 + 0,   tg, 0, 0, 0};
            int5 vc1 = {12288 + h * 192 + 64,  tg, 0, 0, 0};
            int5 vc2 = {12288 + h * 192 + 128, tg, 0, 0, 0};
            __global__ unsigned int* vp0 = (__global__ unsigned int*)gen_addr(vc0, qkv);
            __global__ unsigned int* vp1 = (__global__ unsigned int*)gen_addr(vc1, qkv);
            __global__ unsigned int* vp2 = (__global__ unsigned int*)gen_addr(vc2, qkv);

            float64 y_vec = 0.0f;

            #pragma loop_unroll(1)
            for (int r = 0; r < 64; r += 4) {
                float64 sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;
                if (K_slot > 1) {
                    sl0 = gdpb_s_lo[r + 0]; sh0 = gdpb_s_hi[r + 0];
                    sl1 = gdpb_s_lo[r + 1]; sh1 = gdpb_s_hi[r + 1];
                    sl2 = gdpb_s_lo[r + 2]; sh2 = gdpb_s_hi[r + 2];
                    sl3 = gdpb_s_lo[r + 3]; sh3 = gdpb_s_hi[r + 3];
                } else {
                    int5 s0 = {0, r + 0, h, in_s, sid}, s1 = {64, r + 0, h, in_s, sid};
                    sl0 = v_f32_ld_tnsr_b(s0, ssm_pool, SW_L0CS); sh0 = v_f32_ld_tnsr_b(s1, ssm_pool, SW_L0CS);
                    s0[1] = r + 1; s1[1] = r + 1;
                    sl1 = v_f32_ld_tnsr_b(s0, ssm_pool, SW_L0CS); sh1 = v_f32_ld_tnsr_b(s1, ssm_pool, SW_L0CS);
                    s0[1] = r + 2; s1[1] = r + 2;
                    sl2 = v_f32_ld_tnsr_b(s0, ssm_pool, SW_L0CS); sh2 = v_f32_ld_tnsr_b(s1, ssm_pool, SW_L0CS);
                    s0[1] = r + 3; s1[1] = r + 3;
                    sl3 = v_f32_ld_tnsr_b(s0, ssm_pool, SW_L0CS); sh3 = v_f32_ld_tnsr_b(s1, ssm_pool, SW_L0CS);
                }

                sl0 = sl0 * dec; sh0 = sh0 * dec;
                sl1 = sl1 * dec; sh1 = sh1 * dec;
                sl2 = sl2 * dec; sh2 = sh2 * dec;
                sl3 = sl3 * dec; sh3 = sh3 * dec;

                #define M5B_HH_STEP4(KL, KH, BB, VP) do { \
                    const unsigned int pk0_ = s_u32_ld_g_inc(&(VP)); \
                    const unsigned int pk1_ = s_u32_ld_g_inc(&(VP)); \
                    const float v0_ = as_float(pk0_ << 16); \
                    const float v1_ = as_float(pk0_ & 0xffff0000u); \
                    const float v2_ = as_float(pk1_ << 16); \
                    const float v3_ = as_float(pk1_ & 0xffff0000u); \
                    float64 p0_ = v_f32_mac_b(sh0, (KH), sl0 * (KL)); \
                    float64 p1_ = v_f32_mac_b(sh1, (KH), sl1 * (KL)); \
                    float64 p2_ = v_f32_mac_b(sh2, (KH), sl2 * (KL)); \
                    float64 p3_ = v_f32_mac_b(sh3, (KH), sl3 * (KL)); \
                    M5_SUM64_X4(p0_, p1_, p2_, p3_, c4, c2, c1); \
                    const float64 d0_ = (v0_ - p0_) * (BB); \
                    const float64 d1_ = (v1_ - p1_) * (BB); \
                    const float64 d2_ = (v2_ - p2_) * (BB); \
                    const float64 d3_ = (v3_ - p3_) * (BB); \
                    sl0 = v_f32_mac_b((KL), d0_, sl0); sh0 = v_f32_mac_b((KH), d0_, sh0); \
                    sl1 = v_f32_mac_b((KL), d1_, sl1); sh1 = v_f32_mac_b((KH), d1_, sh1); \
                    sl2 = v_f32_mac_b((KL), d2_, sl2); sh2 = v_f32_mac_b((KH), d2_, sh2); \
                    sl3 = v_f32_mac_b((KL), d3_, sl3); sh3 = v_f32_mac_b((KH), d3_, sh3); \
                } while (0)

                M5B_HH_STEP4(k0_lo, k0_hi, b0, vp0);
                M5B_HH_STEP4(k1_lo, k1_hi, b1, vp1);
                M5B_HH_STEP4(k2_lo, k2_hi, b2, vp2);
                #undef M5B_HH_STEP4

                float64 y0 = v_f32_mac_b(sh0, q_hi, sl0 * q_lo);
                float64 y1 = v_f32_mac_b(sh1, q_hi, sl1 * q_lo);
                float64 y2 = v_f32_mac_b(sh2, q_hi, sl2 * q_lo);
                float64 y3 = v_f32_mac_b(sh3, q_hi, sl3 * q_lo);
                M5_SUM64_X4(y0, y1, y2, y3, c4, c2, c1);
                y_vec = v_f32_sel_eq_i32_b(ilanes, r + 0, y0, y_vec);
                y_vec = v_f32_sel_eq_i32_b(ilanes, r + 1, y1, y_vec);
                y_vec = v_f32_sel_eq_i32_b(ilanes, r + 2, y2, y_vec);
                y_vec = v_f32_sel_eq_i32_b(ilanes, r + 3, y3, y_vec);

                if (K_slot > 1) {
                    gdpb_s_lo[r + 0] = sl0; gdpb_s_hi[r + 0] = sh0;
                    gdpb_s_lo[r + 1] = sl1; gdpb_s_hi[r + 1] = sh1;
                    gdpb_s_lo[r + 2] = sl2; gdpb_s_hi[r + 2] = sh2;
                    gdpb_s_lo[r + 3] = sl3; gdpb_s_hi[r + 3] = sh3;
                    if (save_snaps) {
                        int5 s0 = {0, r + 0, h, t, b}, s1 = {64, r + 0, h, t, b};
                        v_f32_st_tnsr(s0, ssm_snap, sl0); v_f32_st_tnsr(s1, ssm_snap, sh0);
                        s0[1] = r + 1; s1[1] = r + 1;
                        v_f32_st_tnsr(s0, ssm_snap, sl1); v_f32_st_tnsr(s1, ssm_snap, sh1);
                        s0[1] = r + 2; s1[1] = r + 2;
                        v_f32_st_tnsr(s0, ssm_snap, sl2); v_f32_st_tnsr(s1, ssm_snap, sh2);
                        s0[1] = r + 3; s1[1] = r + 3;
                        v_f32_st_tnsr(s0, ssm_snap, sl3); v_f32_st_tnsr(s1, ssm_snap, sh3);
                    }
                } else {
                    int5 s0 = {0, r + 0, h, ou_s, sid}, s1 = {64, r + 0, h, ou_s, sid};
                    v_f32_st_tnsr(s0, ssm_pool, sl0); v_f32_st_tnsr(s1, ssm_pool, sh0);
                    s0[1] = r + 1; s1[1] = r + 1;
                    v_f32_st_tnsr(s0, ssm_pool, sl1); v_f32_st_tnsr(s1, ssm_pool, sh1);
                    s0[1] = r + 2; s1[1] = r + 2;
                    v_f32_st_tnsr(s0, ssm_pool, sl2); v_f32_st_tnsr(s1, ssm_pool, sh2);
                    s0[1] = r + 3; s1[1] = r + 3;
                    v_f32_st_tnsr(s0, ssm_pool, sl3); v_f32_st_tnsr(s1, ssm_pool, sh3);
                }
            }

            int5 yc = {0, h, tg, 0, 0};
            v_f32_st_tnsr(yc, y_out, y_vec);
        }

        if (K_slot > 1 && !save_snaps) {
            #pragma loop_unroll(1)
            for (int r = 0; r < 64; r += 2) {
                int5 s0 = {0,  r,     h, ou_s, sid};
                int5 s1 = {64, r,     h, ou_s, sid};
                int5 s2 = {0,  r + 1, h, ou_s, sid};
                int5 s3 = {64, r + 1, h, ou_s, sid};
                v_f32_st_tnsr(s0, ssm_pool, gdpb_s_lo[r]);
                v_f32_st_tnsr(s1, ssm_pool, gdpb_s_hi[r]);
                v_f32_st_tnsr(s2, ssm_pool, gdpb_s_lo[r + 1]);
                v_f32_st_tnsr(s3, ssm_pool, gdpb_s_hi[r + 1]);
            }
        }
    }
}
