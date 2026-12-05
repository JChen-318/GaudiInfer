// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe ZERO-SPILL + 4-Head Contiguous 1024B-Burst + Fused BF16-Scale GDN Prefill Conv + Shuffle-LUT SiLU + L2-Norm!
// Key breakthroughs vs scalar-head conv_qkvz:
//  1) Processes 4 consecutive heads (1024B contiguous per token = 4x fewer HBM2e DRAM row activations!) in VLM staging.
//  2) Fuses raw FP8 MME epilogue rescale using natural BF16 weight scales (1 BF16 mul per vec -> kills gdn.qkv rescale pass!).
//  3) Processes 1 head at a time from VLM staging + single-float128 SQ4 reduction -> peak ~18 VRF <= 40 -> ZERO VRF spills!
// Tensors (dim 0 fastest):
//   qkv_raw  bf16 [C_or_CplusZ, T]   (raw FP8 MME output; cols 0..C-1 read and rescaled in-register)
//   qkv_sbf  bf16 [C_or_CplusZ]      (natural BF16 per-channel FP8 weight scales)
//   x_sc     f32  [1, T]             (per-token FP8 activation scale)
//   conv_in  bf16 [C, 3]             (already rescaled BF16 conv history)
//   conv_w   bf16 [C, 4]
//   qc       bf16 [128, C_chunk, N * HK]
//   kc       bf16 [128, C_chunk, N * HK]
//   vc       bf16 [128, C_chunk, N * HV]
//   conv_out bf16 [C, 3]             (rescaled BF16 conv tail for next chunk/decode)
// Index space: [ngroups * ((2 * HK + HV) / 4)]. Params: none.
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 cqf_w[16];     // 4 KiB: 4 heads x 4 conv taps
__local__ bfloat128 cqf_s[4];      // 1 KiB: 4 heads BF16 FP8 weight scales
__local__ bfloat128 cqf_st[12];    // 3 KiB: 4 heads x 3-row conv state
__local__ bfloat128 cqf_buf[16];   // 4 KiB: 4 tokens x 4 heads rescaled input staging (buf[dt*4 + q])
__local__ bfloat128 cqf_tab[2];    // 512 B: BF16_SIG4_LUT tables
__local__ uchar256  cqf_sh[3];     // 768 B: shuffle masks c4, c2, c1 -> total 13.25 KiB << 80 KiB VLM!

#define CQF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// Single-float128-at-a-time packed L2-norm sum of 4 bfloat128 vectors -> peak ~10 VRF, ZERO spills!
static inline float64 cqf_sq_dg(bfloat128 u) {
    float128 q = {0};
    q = v_bf16_mac_acc32_b(u, u, q, 0);
    float64 s = q.v1 + q.v2;
    s += v_f32_mov_dual_group_all_b(s, 0xffffffff, 1, 0, 3, 2, CQF_ALL_DG, s);
    s += v_f32_mov_dual_group_all_b(s, 0xffffffff, 2, 3, 0, 1, CQF_ALL_DG, s);
    return s;
}

static inline float64 cqf_rsqrt4_dg(bfloat128 u0, bfloat128 u1, bfloat128 u2, bfloat128 u3, float scale) {
    const int grps = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                     SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    float64 acc = cqf_sq_dg(u0);
    acc = v_f32_mov_dual_group_b(cqf_sq_dg(u1), 0xffffffff, 0, 1, MkWr(1, 1), acc);
    acc = v_f32_mov_dual_group_b(cqf_sq_dg(u2), 0xffffffff, 0, 2, MkWr(1, 1), acc);
    acc = v_f32_mov_dual_group_b(cqf_sq_dg(u3), 0xffffffff, 0, 3, MkWr(1, 1), acc);
    acc += v_f32_mov_group_b(acc, 0xffffffff, grps, acc);
    acc += v_f32_shuffle_b(acc, cqf_sh[0], 0, acc);
    acc += v_f32_shuffle_b(acc, cqf_sh[1], 0, acc);
    acc += v_f32_shuffle_b(acc, cqf_sh[2], 0, acc);
    acc += 1.0e-6f;
    float64 inv = as_float64((int64)0x5f3759df - (as_int64(acc) >> 1));
    const float64 h = 0.5f * acc;
    inv = inv * (1.5f - h * inv * inv);
    inv = inv * (1.5f - h * inv * inv);
    return inv * scale;
}

#define CQF_APPLY_INV4(U0, U1, U2, U3, INV) do {                                                        \
    const float64 __i0 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 0, 0, 0, 0, CQF_ALL_DG, (INV));  \
    const float64 __i1 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 1, 1, 1, 1, CQF_ALL_DG, (INV));  \
    const float64 __i2 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 2, 2, 2, 2, CQF_ALL_DG, (INV));  \
    const float64 __i3 = v_f32_mov_dual_group_all_b((INV), 0xffffffff, 3, 3, 3, 3, CQF_ALL_DG, (INV));  \
    const float64_pair_t __p0 = {__i0, __i0}, __p1 = {__i1, __i1};                                      \
    const float64_pair_t __p2 = {__i2, __i2}, __p3 = {__i3, __i3};                                      \
    (U0) = (U0) * v_convert_f32_to_bf16_all_b(__p0);                                                    \
    (U1) = (U1) * v_convert_f32_to_bf16_all_b(__p1);                                                    \
    (U2) = (U2) * v_convert_f32_to_bf16_all_b(__p2);                                                    \
    (U3) = (U3) * v_convert_f32_to_bf16_all_b(__p3);                                                    \
} while (0)

void main(tensor qkv_raw, tensor qkv_sbf, tensor x_sc, tensor conv_in, tensor conv_w,
          tensor qc, tensor kc, tensor vc, tensor conv_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int C_chunk = get_dim_size(qc, 1);
    const int T       = get_dim_size(qkv_raw, 1);
    const int N       = T / C_chunk;
    const int HK      = get_dim_size(qc, 2) / N;
    const int HV      = get_dim_size(vc, 2) / N;
    const int nquads  = (2 * HK + HV) >> 2;
    const int G       = (N >= 32) ? 4 : ((N >= 8) ? 2 : 1);
    const float q_scale = 0.08838834764831845f;

    {
        bfloat128 t0, t1;
        bf16_sig_lut_init(&t0, &t1);
        cqf_tab[0] = t0;
        cqf_tab[1] = t1;
    }
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    cqf_sh[0] = *((uchar256*)&c4u);
    cqf_sh[1] = *((uchar256*)&c2u);
    cqf_sh[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int g_id = idx / nquads;
        const int qid  = idx - g_id * nquads;
        const int tile0 = qid << 2;
        const int c0    = tile0 << 7;
        const int ci0   = g_id * G;
        int ci1 = ci0 + G;
        if (ci1 > N) ci1 = N;
        if (ci0 >= ci1) continue;

        // Preload 4 heads of BF16 FP8 scales + 4x4 conv weights ONCE per work-item!
        for (int q = 0; q < 4; ++q) {
            const int cq = c0 + (q << 7);
            int5 sc = {cq, 0, 0, 0, 0};
            cqf_s[q] = v_bf16_ld_tnsr_b(sc, qkv_sbf);
            int5 wc0 = {cq, 0, 0, 0, 0}, wc1 = {cq, 1, 0, 0, 0}, wc2 = {cq, 2, 0, 0, 0}, wc3 = {cq, 3, 0, 0, 0};
            cqf_w[(q << 2) + 0] = v_bf16_ld_tnsr_b(wc0, conv_w);
            cqf_w[(q << 2) + 1] = v_bf16_ld_tnsr_b(wc1, conv_w);
            cqf_w[(q << 2) + 2] = v_bf16_ld_tnsr_b(wc2, conv_w);
            cqf_w[(q << 2) + 3] = v_bf16_ld_tnsr_b(wc3, conv_w);
        }

        const int kind = tile0 < HK ? 0 : (tile0 < 2 * HK ? 1 : 2);
        const int h0   = kind == 0 ? tile0 : (kind == 1 ? tile0 - HK : tile0 - 2 * HK);
        const int t_start = ci0 * C_chunk;

        // Initialize 3-row conv history for all 4 heads
        if (ci0 == 0) {
            for (int dt = 0; dt < 3; ++dt) {
                int5 ic0 = {c0, dt, 0, 0, 0},       ic1 = {c0 + 128, dt, 0, 0, 0};
                int5 ic2 = {c0 + 256, dt, 0, 0, 0}, ic3 = {c0 + 384, dt, 0, 0, 0};
                cqf_st[0 + dt] = v_bf16_ld_tnsr_b(ic0, conv_in);
                cqf_st[3 + dt] = v_bf16_ld_tnsr_b(ic1, conv_in);
                cqf_st[6 + dt] = v_bf16_ld_tnsr_b(ic2, conv_in);
                cqf_st[9 + dt] = v_bf16_ld_tnsr_b(ic3, conv_in);
            }
        } else {
            for (int dt = 0; dt < 3; ++dt) {
                const int td = t_start - 3 + dt;
                int5 xsc = {0, td, 0, 0, 0};
                const bfloat128 xsb = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(xsc, x_sc));
                int5 rc0 = {c0, td, 0, 0, 0},       rc1 = {c0 + 128, td, 0, 0, 0};
                int5 rc2 = {c0 + 256, td, 0, 0, 0}, rc3 = {c0 + 384, td, 0, 0, 0};
                const bfloat128 r0 = v_bf16_ld_tnsr_b(rc0, qkv_raw, SW_L0CS);
                const bfloat128 r1 = v_bf16_ld_tnsr_b(rc1, qkv_raw, SW_L0CS);
                const bfloat128 r2 = v_bf16_ld_tnsr_b(rc2, qkv_raw, SW_L0CS);
                const bfloat128 r3 = v_bf16_ld_tnsr_b(rc3, qkv_raw, SW_L0CS);
                cqf_st[0 + dt] = r0 * (cqf_s[0] * xsb);
                cqf_st[3 + dt] = r1 * (cqf_s[1] * xsb);
                cqf_st[6 + dt] = r2 * (cqf_s[2] * xsb);
                cqf_st[9 + dt] = r3 * (cqf_s[3] * xsb);
            }
        }

        const float norm_sc = (kind == 0) ? q_scale : 1.0f;

        #pragma loop_unroll(1)
        for (int ci = ci0; ci < ci1; ++ci) {
            const int t0  = ci * C_chunk;
            const int bh0 = (kind < 2) ? (ci * HK + h0) : (ci * HV + h0);

            #pragma loop_unroll(1)
            for (int r = 0; r < C_chunk; r += 4) {
                // Phase A: 2x4 = 8 contiguous 256B loads (2 KiB/TPC in-flight, 1024B burst per token!) + fused BF16 rescale!
                const int ta = t0 + r;
                {
                    int5 xsa = {0, ta + 0, 0, 0, 0}, xsb = {0, ta + 1, 0, 0, 0};
                    const bfloat128 sa = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(xsa, x_sc));
                    const bfloat128 sb = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(xsb, x_sc));
                    int5 a0 = {c0, ta + 0, 0, 0, 0}, a1 = {c0 + 128, ta + 0, 0, 0, 0};
                    int5 a2 = {c0 + 256, ta + 0, 0, 0, 0}, a3 = {c0 + 384, ta + 0, 0, 0, 0};
                    int5 b0 = {c0, ta + 1, 0, 0, 0}, b1 = {c0 + 128, ta + 1, 0, 0, 0};
                    int5 b2 = {c0 + 256, ta + 1, 0, 0, 0}, b3 = {c0 + 384, ta + 1, 0, 0, 0};
                    const bfloat128 va0 = v_bf16_ld_tnsr_b(a0, qkv_raw, SW_L0CS);
                    const bfloat128 va1 = v_bf16_ld_tnsr_b(a1, qkv_raw, SW_L0CS);
                    const bfloat128 va2 = v_bf16_ld_tnsr_b(a2, qkv_raw, SW_L0CS);
                    const bfloat128 va3 = v_bf16_ld_tnsr_b(a3, qkv_raw, SW_L0CS);
                    const bfloat128 vb0 = v_bf16_ld_tnsr_b(b0, qkv_raw, SW_L0CS);
                    const bfloat128 vb1 = v_bf16_ld_tnsr_b(b1, qkv_raw, SW_L0CS);
                    const bfloat128 vb2 = v_bf16_ld_tnsr_b(b2, qkv_raw, SW_L0CS);
                    const bfloat128 vb3 = v_bf16_ld_tnsr_b(b3, qkv_raw, SW_L0CS);
                    const bfloat128 ws0 = cqf_s[0], ws1 = cqf_s[1], ws2 = cqf_s[2], ws3 = cqf_s[3];
                    cqf_buf[0] = va0 * (ws0 * sa); cqf_buf[1] = va1 * (ws1 * sa);
                    cqf_buf[2] = va2 * (ws2 * sa); cqf_buf[3] = va3 * (ws3 * sa);
                    cqf_buf[4] = vb0 * (ws0 * sb); cqf_buf[5] = vb1 * (ws1 * sb);
                    cqf_buf[6] = vb2 * (ws2 * sb); cqf_buf[7] = vb3 * (ws3 * sb);
                }
                {
                    int5 xsc = {0, ta + 2, 0, 0, 0}, xsd = {0, ta + 3, 0, 0, 0};
                    const bfloat128 sc = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(xsc, x_sc));
                    const bfloat128 sd = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr(xsd, x_sc));
                    int5 a0 = {c0, ta + 2, 0, 0, 0}, a1 = {c0 + 128, ta + 2, 0, 0, 0};
                    int5 a2 = {c0 + 256, ta + 2, 0, 0, 0}, a3 = {c0 + 384, ta + 2, 0, 0, 0};
                    int5 b0 = {c0, ta + 3, 0, 0, 0}, b1 = {c0 + 128, ta + 3, 0, 0, 0};
                    int5 b2 = {c0 + 256, ta + 3, 0, 0, 0}, b3 = {c0 + 384, ta + 3, 0, 0, 0};
                    const bfloat128 va0 = v_bf16_ld_tnsr_b(a0, qkv_raw, SW_L0CS);
                    const bfloat128 va1 = v_bf16_ld_tnsr_b(a1, qkv_raw, SW_L0CS);
                    const bfloat128 va2 = v_bf16_ld_tnsr_b(a2, qkv_raw, SW_L0CS);
                    const bfloat128 va3 = v_bf16_ld_tnsr_b(a3, qkv_raw, SW_L0CS);
                    const bfloat128 vb0 = v_bf16_ld_tnsr_b(b0, qkv_raw, SW_L0CS);
                    const bfloat128 vb1 = v_bf16_ld_tnsr_b(b1, qkv_raw, SW_L0CS);
                    const bfloat128 vb2 = v_bf16_ld_tnsr_b(b2, qkv_raw, SW_L0CS);
                    const bfloat128 vb3 = v_bf16_ld_tnsr_b(b3, qkv_raw, SW_L0CS);
                    const bfloat128 ws0 = cqf_s[0], ws1 = cqf_s[1], ws2 = cqf_s[2], ws3 = cqf_s[3];
                    cqf_buf[8]  = va0 * (ws0 * sc); cqf_buf[9]  = va1 * (ws1 * sc);
                    cqf_buf[10] = va2 * (ws2 * sc); cqf_buf[11] = va3 * (ws3 * sc);
                    cqf_buf[12] = vb0 * (ws0 * sd); cqf_buf[13] = vb1 * (ws1 * sd);
                    cqf_buf[14] = vb2 * (ws2 * sd); cqf_buf[15] = vb3 * (ws3 * sd);
                }

                // Phase B: 1 head at a time from VLM -> ZERO VRF spills!
                #pragma loop_unroll(1)
                for (int q = 0; q < 4; ++q) {
                    const int sb = q * 3, wb = q << 2;
                    const bfloat128 s0 = cqf_st[sb + 0], s1 = cqf_st[sb + 1], s2 = cqf_st[sb + 2];
                    const bfloat128 d0 = cqf_buf[0 + q], d1 = cqf_buf[4 + q];
                    const bfloat128 d2 = cqf_buf[8 + q], d3 = cqf_buf[12 + q];
                    cqf_st[sb + 0] = d1; cqf_st[sb + 1] = d2; cqf_st[sb + 2] = d3;

                    const bfloat128 w0 = cqf_w[wb + 0];
                    bfloat128 x0 = s0 * w0, x1 = s1 * w0, x2 = s2 * w0, x3 = d0 * w0;
                    const bfloat128 w1 = cqf_w[wb + 1];
                    x0 = v_bf16_mac_b(s1, w1, x0); x1 = v_bf16_mac_b(s2, w1, x1);
                    x2 = v_bf16_mac_b(d0, w1, x2); x3 = v_bf16_mac_b(d1, w1, x3);
                    const bfloat128 w2 = cqf_w[wb + 2];
                    x0 = v_bf16_mac_b(s2, w2, x0); x1 = v_bf16_mac_b(d0, w2, x1);
                    x2 = v_bf16_mac_b(d1, w2, x2); x3 = v_bf16_mac_b(d2, w2, x3);
                    const bfloat128 w3 = cqf_w[wb + 3];
                    x0 = v_bf16_mac_b(d0, w3, x0); x1 = v_bf16_mac_b(d1, w3, x1);
                    x2 = v_bf16_mac_b(d2, w3, x2); x3 = v_bf16_mac_b(d3, w3, x3);

                    bfloat128 sg0, sg1, sg2, sg3;
                    {
                        const bfloat128 tab0 = cqf_tab[0], tab1 = cqf_tab[1];
                        BF16_SIG4_LUT(x0, x1, x2, x3, tab0, tab1, sg0, sg1, sg2, sg3);
                    }
                    bfloat128 u0 = x0 * sg0, u1 = x1 * sg1, u2 = x2 * sg2, u3 = x3 * sg3;

                    const int bh = bh0 + q;
                    int5 oc0 = {0, r + 0, bh, 0, 0}, oc1 = {0, r + 1, bh, 0, 0};
                    int5 oc2 = {0, r + 2, bh, 0, 0}, oc3 = {0, r + 3, bh, 0, 0};
                    if (kind == 2) {
                        v_bf16_st_tnsr(oc0, vc, u0); v_bf16_st_tnsr(oc1, vc, u1);
                        v_bf16_st_tnsr(oc2, vc, u2); v_bf16_st_tnsr(oc3, vc, u3);
                    } else {
                        const float64 inv = cqf_rsqrt4_dg(u0, u1, u2, u3, norm_sc);
                        CQF_APPLY_INV4(u0, u1, u2, u3, inv);
                        if (kind == 0) {
                            v_bf16_st_tnsr(oc0, qc, u0); v_bf16_st_tnsr(oc1, qc, u1);
                            v_bf16_st_tnsr(oc2, qc, u2); v_bf16_st_tnsr(oc3, qc, u3);
                        } else {
                            v_bf16_st_tnsr(oc0, kc, u0); v_bf16_st_tnsr(oc1, kc, u1);
                            v_bf16_st_tnsr(oc2, kc, u2); v_bf16_st_tnsr(oc3, kc, u3);
                        }
                    }
                }
            }
        }

        if (ci1 == N) {
            for (int q = 0; q < 4; ++q) {
                const int cq = c0 + (q << 7);
                const int sb = q * 3;
                int5 cc0 = {cq, 0, 0, 0, 0}, cc1 = {cq, 1, 0, 0, 0}, cc2 = {cq, 2, 0, 0, 0};
                v_bf16_st_tnsr(cc0, conv_out, cqf_st[sb + 0]);
                v_bf16_st_tnsr(cc1, conv_out, cqf_st[sb + 1]);
                v_bf16_st_tnsr(cc2, conv_out, cqf_st[sb + 2]);
            }
        }
    }
}
